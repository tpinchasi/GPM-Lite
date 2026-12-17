"""Starting vLLM for what the agent downloaded (D97).

The launcher runs on the machine, from the agent's archive, when the machine's own restart
script calls it. Against a fake process starter: nothing here starts a real process, needs a
GPU, or installs vLLM.
"""

import json
import signal
import subprocess
import time
from pathlib import Path

import httpx
import pytest
from gpm_agent import modelhub, vllm_launch

BIG = "nvidia/Gemma-4-26B-A4B-NVFP4"
EMBED = "nomic-ai/nomic-embed-text-v1.5"


def downloaded(models_dir, repo, size):
    into = modelhub.directory_for(models_dir, repo)
    into.mkdir(parents=True, exist_ok=True)
    (into / "model.safetensors").write_bytes(b"w" * size)
    (into / modelhub.COMPLETE_MARKER).write_text(f"{size}\n")
    return into


class Processes:
    """Records what would have been started, and hands out pids."""

    def __init__(self):
        self.started: list[list[str]] = []
        self.envs: list[dict] = []
        self.killed: list[tuple[int, int]] = []
        self.alive: set[int] = set()
        self.env_of: dict[int, dict] = {}
        self.argv_of: dict[int, list[str]] = {}
        self._next = 1000

    def popen(self, argv, **kwargs):
        assert "shell" not in kwargs, "never through a shell"
        assert isinstance(argv, list), "always an argument list"
        self.started.append(argv)
        self.envs.append(kwargs.get("env") or {})
        self._next += 1
        self.env_of[self._next] = kwargs.get("env") or {}
        self.argv_of[self._next] = argv
        self.alive.add(self._next)
        return type("Process", (), {"pid": self._next})()

    def engines(self):
        """The `vllm serve` processes started, in order."""
        return [argv for argv in self.started if argv[1:2] == ["serve"]]

    def kill(self, pid, sig):
        self.killed.append((pid, sig))
        if sig in (signal.SIGTERM, signal.SIGKILL):
            self.alive.discard(pid)

    def cmdline(self, pid):
        """A started process's command line as /proc gives it; None for any other number."""
        argv = self.argv_of.get(pid)
        return "\0".join(argv).encode() if argv and pid in self.alive else None

    def launch(self, models_dir, **kwargs):
        kwargs.setdefault("cmdline", self.cmdline)
        kwargs.setdefault("probe_card", lambda: None)  # no driver to ask on the test machine
        kwargs.setdefault("probe_devices", lambda env: [])
        return vllm_launch.launch(
            models_dir, 8000, env={}, popen=self.popen, kill=self.kill,
            alive=lambda pid: pid in self.alive, agent="/var/run/gpm/gpm-agent.pyz",
            python="python3", **kwargs,
        )


# --- a machine that has just booted ---


def test_nothing_on_disk_starts_nothing_and_is_not_an_error(tmp_path):
    """The ordinary state of a machine at boot: the models are not fetched yet."""
    processes = Processes()
    started = processes.launch(tmp_path)
    assert started.engines == [] and processes.started == []


def test_a_download_still_in_progress_is_not_started(tmp_path):
    """An engine started on half a model fails in ways that look like the model's fault."""
    partial = modelhub.directory_for(tmp_path, BIG)
    partial.mkdir(parents=True)
    (partial / "model.safetensors").write_bytes(b"w" * 100)

    processes = Processes()
    assert processes.launch(tmp_path).engines == []


# --- one model ---


def test_one_model_gets_one_engine_on_the_pools_port(tmp_path):
    downloaded(tmp_path, BIG, 1000)
    processes = Processes()
    started = processes.launch(tmp_path)

    (argv,) = processes.started
    assert argv[:3] == ["vllm", "serve", str(modelhub.directory_for(tmp_path, BIG))]
    assert argv[argv.index("--served-model-name") + 1] == BIG, "served under its repository"
    assert argv[argv.index("--port") + 1] == "8000"
    assert argv[argv.index("--host") + 1] == "127.0.0.1", "loopback only (D77)"
    assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.9"
    assert started.proxy is None


def test_the_pools_numbers_are_passed_on_and_only_those_present(tmp_path):
    downloaded(tmp_path, BIG, 1000)
    processes = Processes()
    vllm_launch.launch(
        tmp_path, 8000, popen=processes.popen, kill=processes.kill, alive=lambda pid: False,
        env={"GPM_VLLM_MAX_NUM_SEQS": "84", "GPM_VLLM_MAX_MODEL_LEN": "32768"},
        probe_card=lambda: None, probe_devices=lambda env: [],
    )
    (argv,) = processes.started
    assert argv[argv.index("--max-num-seqs") + 1] == "84"
    assert argv[argv.index("--max-model-len") + 1] == "32768"
    assert "--max-num-batched-tokens" not in argv, "absent means the engine's own default"


def test_several_models_on_disk_serve_the_first_and_say_so(tmp_path):
    """A machine holds one model: two engines fighting for one card's memory is worse than one,
    and silence about the second would look like the pool dropped it."""
    downloaded(tmp_path, BIG, 1000)
    downloaded(tmp_path, EMBED, 10)
    processes = Processes()
    started = processes.launch(tmp_path)
    assert len(processes.started) == 1
    assert started.skipped == [BIG] or started.skipped == [EMBED]


# --- starting again is a restart, not a second copy ---


def test_starting_again_stops_what_the_last_start_began(tmp_path):
    downloaded(tmp_path, BIG, 1000)
    processes = Processes()
    first = processes.launch(tmp_path)
    (first_pid,) = first.pids()

    processes.launch(tmp_path)

    assert (first_pid, signal.SIGTERM) in processes.killed
    assert len(processes.started) == 2


def test_models_that_arrive_with_another_machines_state_bring_none_of_it(tmp_path):
    # A sibling's copy or a reused volume brings whatever was in its models directory (D139).
    # Another machine's process ids must never be signalled here, nor its record read as ours.
    models = tmp_path / "models"
    downloaded(models, BIG, 1000)
    elsewhere = tmp_path / "elsewhere"
    downloaded(elsewhere, BIG, 1000)
    processes = Processes()
    theirs = processes.launch(elsewhere)
    for name in vllm_launch.LEGACY_STATE[:2]:
        source = vllm_launch.state_dir_for(elsewhere) / name
        (models / name).write_text(source.read_text())
    (their_pid,) = theirs.pids()
    processes.killed.clear()

    assert vllm_launch.read_record(models) is None, "their record is not this machine's"
    assert vllm_launch.failed_engines(models, served=[]) == {}
    processes.launch(models, cmdline=lambda pid: None)  # their numbers name nothing on this machine

    assert (their_pid, signal.SIGTERM) not in processes.killed
    assert not any((models / name).exists() for name in vllm_launch.LEGACY_STATE), "removed, unread"
    assert not any(p.name.startswith(".gpm") for p in models.iterdir()), "nothing of ours in the models"
    assert vllm_launch.read_record(models)["engines"], "ours is kept beside them"


def test_a_process_already_gone_is_not_an_error(tmp_path):
    downloaded(tmp_path, BIG, 1000)
    processes = Processes()
    processes.launch(tmp_path)
    processes.alive.clear()
    processes.launch(tmp_path)
    assert processes.killed == [], "nothing alive to stop"


# --- the fetch's completion marker ---


class Hub:
    def __init__(self, files, cut_after=None):
        self.files, self.cut_after = files, cut_after

    def client(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.startswith("/api/models/"):
                return httpx.Response(200, json=[
                    {"type": "file", "path": n, "size": len(b)} for n, b in self.files.items()
                ])
            name = request.url.path.split("/resolve/main/", 1)[-1]
            body = self.files[name]
            asked = request.headers.get("Range")
            start = int(asked.removeprefix("bytes=").rstrip("-")) if asked else 0
            body = body[start:]
            if self.cut_after is not None:
                body = body[: self.cut_after]
            return httpx.Response(206 if asked else 200, content=body)

        return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_the_marker_is_written_only_once_every_file_has_landed(tmp_path):
    hub = Hub({"config.json": b"{}", "model.safetensors": b"w" * 4096}, cut_after=1000)
    async with hub.client() as client:
        with pytest.raises(modelhub.HubRefused, match="resume"):
            async for _ in modelhub.fetch(BIG, tmp_path, client=client):
                pass
    into = modelhub.directory_for(tmp_path, BIG)
    assert not (into / modelhub.COMPLETE_MARKER).exists(), "a cut download is not complete"

    hub.cut_after = None
    async with hub.client() as client:
        async for _ in modelhub.fetch(BIG, tmp_path, client=client):
            pass
    assert (into / modelhub.COMPLETE_MARKER).exists()


async def test_a_fetch_that_starts_again_is_not_complete_until_it_finishes(tmp_path):
    """Whatever an earlier fetch left behind, this one says when it is done."""
    into = downloaded(tmp_path, BIG, 10)
    hub = Hub({"model.safetensors": b"w" * 4096}, cut_after=100)
    async with hub.client() as client:
        with pytest.raises(modelhub.HubRefused):
            async for _ in modelhub.fetch(BIG, tmp_path, client=client):
                pass
    assert not (into / modelhub.COMPLETE_MARKER).exists()


# --- named options (D100) ---


def with_family(directory, family):
    (directory / "config.json").write_text(json.dumps({"model_type": family}))
    return directory


def test_tool_calling_on_gemma_4_starts_its_parser(tmp_path):
    with_family(downloaded(tmp_path, BIG, 100), "gemma4")
    processes = Processes()
    started = processes.launch(tmp_path, options=["tool_calling", "reasoning"])
    argv = processes.started[0]
    assert argv[-5:] == ["--enable-auto-tool-choice", "--tool-call-parser", "gemma4",
                         "--reasoning-parser", "gemma4"]
    assert started.not_applied == []


def test_a_family_without_the_option_starts_without_it_and_says_so(tmp_path):
    """An embedding model has no tool calling; refusing to start it would take down the rest."""
    with_family(downloaded(tmp_path, EMBED, 100), "nomic_bert")
    processes = Processes()
    started = processes.launch(tmp_path, options=["tool_calling"])
    assert "--enable-auto-tool-choice" not in processes.started[0]
    assert started.not_applied == [f"tool_calling for {EMBED} (family nomic_bert)"]


def test_a_model_with_no_readable_family_starts_without_options(tmp_path):
    downloaded(tmp_path, BIG, 100)  # no config.json
    processes = Processes()
    started = processes.launch(tmp_path, options=["reasoning"])
    assert "--reasoning-parser" not in processes.started[0]
    assert "family unknown" in started.not_applied[0]


def test_an_option_the_launcher_does_not_know_is_refused(tmp_path):
    with_family(downloaded(tmp_path, BIG, 100), "gemma4")
    with pytest.raises(ValueError, match="unknown option"):
        Processes().launch(tmp_path, options=["--trust-remote-code"])


def test_the_command_line_accepts_only_the_named_options():
    """What the pool writes into the machine's start is a name from a closed list, never a flag."""
    import argparse

    parser = argparse.ArgumentParser()
    vllm_launch.add_arguments(parser)
    ok = parser.parse_args(["--models-dir", "/m", "--port", "8000", "--option", "tool_calling"])
    assert ok.option == ["tool_calling"]
    with pytest.raises(SystemExit):
        parser.parse_args(["--models-dir", "/m", "--port", "8000", "--option", "--chat-template=/etc/x"])


# --- the model's share of the card (D104) ---

GB = 1024**3


def test_the_model_gets_the_launchers_share_where_its_weights_and_a_cache_reserve_fit():
    assert vllm_launch.memory_plan(16 * GB, 48 * GB) == (0.9, None)


def test_a_model_that_does_not_fit_is_refused_with_the_arithmetic():
    """Weights, a tenth over for loading them, and a cache reserve, within nine tenths of the card."""
    _, refused = vllm_launch.memory_plan(40 * GB, 48 * GB)
    assert refused is not None
    assert "needs" in refused and "this card gives" in refused and "a larger card" in refused


def test_a_card_of_unknown_size_is_left_to_the_engine():
    assert vllm_launch.memory_plan(16 * GB, None) == (0.9, None)


def test_a_refused_model_starts_nothing_and_says_why_where_the_agent_reads_it(tmp_path):
    downloaded(tmp_path, BIG, 19_000)
    processes = Processes()
    started = processes.launch(tmp_path, card_bytes=20_000)  # far too small
    assert started.refused and processes.started == []
    record = vllm_launch.read_record(tmp_path)
    assert record["refused"] == started.refused
    assert set(record["plan"]["models"]) == {BIG}
    assert vllm_launch.failed_engines(tmp_path, served=[]) == {BIG: started.refused}


def test_what_was_started_is_recorded_with_its_process_and_log(tmp_path):
    downloaded(tmp_path, BIG, 100)
    processes = Processes()
    processes.launch(tmp_path, card_bytes=48 * GB)
    (engine,) = vllm_launch.read_record(tmp_path)["engines"]
    assert engine["model"] == BIG and engine["pid"] in processes.alive
    assert engine["log"].endswith("nvidia__Gemma-4-26B-A4B-NVFP4.log")


# --- a process that dies is a failure, not a model still loading (D104) ---


def test_a_process_that_exited_without_serving_is_reported_with_its_logs_reason(tmp_path):
    downloaded(tmp_path, BIG, 100)
    processes = Processes()
    processes.launch(tmp_path, card_bytes=48 * GB)
    (engine,) = vllm_launch.read_record(tmp_path)["engines"]
    Path(engine["log"]).write_text(
        "(APIServer pid=1657) INFO loading\n"
        "(APIServer pid=1657) ValueError: Chunked MM input disabled but max_tokens_per_mm_item (2496) is larger than max_num_batched_tokens (1536).\n"
        "(APIServer pid=1657) INFO shutting down\n"
    )
    processes.alive.discard(engine["pid"])
    failed = vllm_launch.failed_engines(tmp_path, served=[], alive=lambda pid: pid in processes.alive)
    assert set(failed) == {BIG}
    assert failed[BIG].startswith("its vLLM process exited before serving it: ValueError: Chunked MM input")
    assert "(APIServer" not in failed[BIG], "the process prefix is not the reason"


def test_a_process_still_up_is_loading_however_long_it_takes(tmp_path):
    downloaded(tmp_path, BIG, 100)
    processes = Processes()
    processes.launch(tmp_path, card_bytes=48 * GB)
    assert vllm_launch.failed_engines(tmp_path, served=[], alive=lambda pid: pid in processes.alive) == {}


def test_a_model_being_served_is_never_failed_whatever_its_pid_says(tmp_path):
    downloaded(tmp_path, BIG, 100)
    processes = Processes()
    processes.launch(tmp_path, card_bytes=48 * GB)
    assert vllm_launch.failed_engines(tmp_path, served=[BIG], alive=lambda pid: False) == {}


def test_a_new_launch_forgets_the_last_launchs_record(tmp_path):
    downloaded(tmp_path, BIG, 100)
    processes = Processes()
    processes.launch(tmp_path, card_bytes=20_000)  # refused
    assert vllm_launch.read_record(tmp_path)["refused"]
    processes.launch(tmp_path, card_bytes=48 * GB)  # fits
    assert vllm_launch.read_record(tmp_path)["refused"] is None


# --- a machine with several cards: a copy of its model on each (D107) ---

SMALL = "google/gemma-4-E4B-it"


def test_the_model_runs_once_on_each_card_pinned_to_it(tmp_path):
    """Found live: a 2x H100 host ran everything on card 0, and card 1 sat at 4 MiB."""
    downloaded(tmp_path, SMALL, 15_000)
    processes = Processes()
    started = processes.launch(tmp_path, devices=["0", "1"])

    engines = vllm_launch.read_record(tmp_path)["engines"]
    assert len(engines) == 2, "one model, two cards"
    assert sorted(e["card"] for e in engines) == ["0", "1"]
    assert {e["model"] for e in engines} == {SMALL}
    for engine in engines:
        assert processes.env_of[engine["pid"]]["CUDA_VISIBLE_DEVICES"] == engine["card"], "each copy sees only its card"
    assert sorted(e["port"] for e in engines) == [8001, 8002]
    # The memory plan is per card: each copy gets the same share of its own card.
    assert engines[0]["memory_share"] == engines[1]["memory_share"]

    upstreams = json.loads((vllm_launch.state_dir_for(tmp_path) / vllm_launch.UPSTREAMS_FILE).read_text())
    assert len(upstreams[SMALL]) == 2, "the router is told about both copies"
    assert started.proxy["port"] == 8000


def test_the_hosts_workers_are_split_between_its_copies(tmp_path):
    """The pool gives a host its workers for all its cards; vLLM's limit is per process, so a
    copy per card at the whole number would admit twice what the pool asked for."""
    downloaded(tmp_path, BIG, 1000)
    processes = Processes()
    vllm_launch.launch(
        tmp_path, 8000, popen=processes.popen, kill=processes.kill, alive=lambda pid: False,
        env={"GPM_VLLM_MAX_NUM_SEQS": "13", "GPM_VLLM_MAX_NUM_BATCHED_TOKENS": "8192"},
        devices=["0", "1"], probe_card=lambda: None,
    )
    engines = [argv for argv in processes.started if argv[0] == "vllm"]
    assert [argv[argv.index("--max-num-seqs") + 1] for argv in engines] == ["7", "7"], "rounded up"
    assert all(argv[argv.index("--max-num-batched-tokens") + 1] == "8192" for argv in engines), \
        "a batch is per process already, and is not split"


def test_one_model_on_two_cards_still_gets_the_router(tmp_path):
    """The pool dials one port: two copies need something in front."""
    downloaded(tmp_path, BIG, 1000)
    processes = Processes()
    started = processes.launch(tmp_path, devices=["0", "1"])
    assert [e["port"] for e in started.engines] == [8001, 8002]
    assert started.proxy and started.proxy["port"] == 8000
    assert processes.started[-1][2] == "proxy"


def test_one_card_is_exactly_as_before(tmp_path):
    downloaded(tmp_path, BIG, 1000)
    processes = Processes()
    started = processes.launch(tmp_path, devices=["0"])
    (engine,) = started.engines
    assert engine["port"] == 8000 and engine["card"] is None and started.proxy is None
    assert "CUDA_VISIBLE_DEVICES" not in processes.envs[0], "nothing pinned where there is no choice"


def test_the_cards_are_those_the_environment_allows_or_the_driver_lists():
    def driver(argv, **kwargs):
        return type("Done", (), {"stdout": "0\n1\n"})()

    def no_driver(argv, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    assert vllm_launch.card_devices({}, run=driver) == ["0", "1"]
    assert vllm_launch.card_devices({"CUDA_VISIBLE_DEVICES": "2,3"}, run=driver) == ["2", "3"], \
        "a machine limited to some cards is held to them"
    assert vllm_launch.card_devices({}, run=no_driver) == []


def test_a_copy_that_died_is_reported_with_its_card(tmp_path):
    """A model is served once every copy answers, so one dead copy fails it — and the operator
    needs to know which card to look at."""
    downloaded(tmp_path, BIG, 100)
    processes = Processes()
    processes.launch(tmp_path, devices=["0", "1"])
    record = vllm_launch.read_record(tmp_path)
    dead = next(e for e in record["engines"] if e["card"] == "1")
    Path(dead["log"]).write_text("(APIServer pid=9) torch.OutOfMemoryError: CUDA out of memory\n")
    processes.alive.discard(dead["pid"])
    failed = vllm_launch.failed_engines(tmp_path, served=[], alive=lambda pid: pid in processes.alive)
    assert failed[BIG].startswith("its vLLM process on card 1 exited before serving it: torch.OutOfMemoryError")
    assert dead["log"].endswith(".card1.log"), "each copy writes its own log"


# --- a model split across a group of cards (D114) ---


def split_launch(processes, models_dir, cards, per_copy, **kwargs):
    return vllm_launch.launch(
        models_dir, 8000, popen=processes.popen, kill=processes.kill, alive=lambda pid: False,
        env={"GPM_VLLM_CARDS_PER_COPY": str(per_copy), "GPM_VLLM_MAX_NUM_SEQS": "12"},
        devices=cards, probe_card=lambda: None, agent="/var/run/gpm/gpm-agent.pyz", python="python3",
        **kwargs,
    )


def with_heads(directory, heads, *, under_text_config=False):
    config = {"model_type": "gemma4", "num_attention_heads": heads}
    if under_text_config:
        config = {"model_type": "gemma4", "text_config": {"num_attention_heads": heads}}
    (directory / "config.json").write_text(json.dumps(config))


def test_a_model_split_across_two_cards_runs_once_per_pair(tmp_path):
    """Four cards, two to a copy: two copies, each one vLLM process across its pair."""
    with_heads(downloaded(tmp_path, BIG, 1000), 32)
    processes = Processes()
    started = split_launch(processes, tmp_path, ["0", "1", "2", "3"], 2)

    assert started.refused is None
    assert [e["card"] for e in started.engines] == ["0,1", "2,3"]
    assert [env["CUDA_VISIBLE_DEVICES"] for env in processes.envs[:2]] == ["0,1", "2,3"]
    engines = [argv for argv in processes.started if argv[0] == "vllm"]
    assert all(argv[argv.index("--tensor-parallel-size") + 1] == "2" for argv in engines)
    assert [argv[argv.index("--max-num-seqs") + 1] for argv in engines] == ["6", "6"], \
        "the host's workers are split between its two copies, not its four cards"
    assert started.proxy and started.proxy["port"] == 8000, "two copies, one port: the router"
    assert started.engines[0]["log"].endswith(".card0-1.log")
    assert started.plan["cards_per_copy"] == 2


def test_one_group_of_cards_is_one_copy_pinned_to_it(tmp_path):
    downloaded(tmp_path, BIG, 1000)
    processes = Processes()
    started = split_launch(processes, tmp_path, ["0", "1"], 2)
    (engine,) = started.engines
    assert engine["card"] == "0,1" and engine["port"] == 8000 and started.proxy is None


def test_a_machine_whose_cards_do_not_make_whole_groups_is_refused(tmp_path):
    downloaded(tmp_path, BIG, 1000)
    processes = Processes()
    started = split_launch(processes, tmp_path, ["0", "1", "2"], 2)
    assert processes.started == []
    assert "has 3, which is not a whole number of groups of 2" in started.refused
    assert vllm_launch.read_record(tmp_path)["refused"] == started.refused, "said where the agent reads it"


def test_a_split_with_no_cards_listed_is_refused(tmp_path):
    downloaded(tmp_path, BIG, 1000)
    processes = Processes()
    started = split_launch(processes, tmp_path, [], 2)
    assert processes.started == [] and "the driver lists none" in started.refused


def test_a_model_whose_heads_do_not_divide_is_refused_before_anything_starts(tmp_path):
    """vLLM would refuse at start, after the machine was rented and the weights fetched."""
    with_heads(downloaded(tmp_path, BIG, 1000), 12)
    processes = Processes()
    started = split_launch(processes, tmp_path, ["0", "1", "2", "3", "4", "5", "6", "7"], 8)
    assert processes.started == []
    assert started.refused == (
        f"{BIG} has 12 attention heads, which do not divide between 8 cards; split it across fewer cards"
    )


def test_the_heads_of_a_model_built_around_a_text_model_are_read_from_it(tmp_path):
    with_heads(downloaded(tmp_path, BIG, 1000), 6, under_text_config=True)
    assert vllm_launch.attention_heads(modelhub.directory_for(tmp_path, BIG)) == 6
    assert "6 attention heads" in vllm_launch.split_refusal([modelhub.directory_for(tmp_path, BIG)], 4)


def test_a_model_that_does_not_state_its_heads_is_left_to_the_engine(tmp_path):
    downloaded(tmp_path, BIG, 1000)
    assert vllm_launch.split_refusal([modelhub.directory_for(tmp_path, BIG)], 2) is None


def test_a_split_puts_a_share_of_the_weights_on_each_card():
    """A model refused on one card fits two: each card holds half of it."""
    card = 24 * 10**9
    _, alone = vllm_launch.memory_plan(30 * 10**9, card)
    assert alone is not None
    share, split = vllm_launch.memory_plan(30 * 10**9, card, 2)
    assert split is None and share == 0.9
    _, still = vllm_launch.memory_plan(60 * 10**9, card, 2)
    assert "split across 2 cards" in still and "or the model split across more cards" in still


def test_a_split_that_is_not_a_power_of_two_is_refused():
    placements, why = vllm_launch.card_groups(["0", "1", "2"], 3)
    assert placements == [] and "not 3" in why


def test_one_card_per_copy_is_d107_exactly():
    assert vllm_launch.card_groups(["0", "1"], 1) == (["0", "1"], None)
    assert vllm_launch.card_groups(["0"], 1) == ([None], None)
    assert vllm_launch.cards_per_copy({}) == 1
    assert vllm_launch.cards_per_copy({"GPM_VLLM_CARDS_PER_COPY": "x"}) == 1


def test_a_group_that_died_is_reported_with_its_cards(tmp_path):
    downloaded(tmp_path, BIG, 100)
    processes = Processes()
    split_launch(processes, tmp_path, ["0", "1", "2", "3"], 2)
    record = vllm_launch.read_record(tmp_path)
    dead = next(e for e in record["engines"] if e["card"] == "2,3")
    Path(dead["log"]).write_text("(APIServer pid=9) RuntimeError: NCCL error\n")
    failed = vllm_launch.failed_engines(tmp_path, served=[], alive=lambda pid: pid != dead["pid"])
    assert failed[BIG].startswith("its vLLM process on cards 2,3 exited before serving it: RuntimeError: NCCL")


# --- a model that arrived by a copy (D116) ---


def test_a_marker_that_arrived_before_the_weights_is_not_a_complete_model(tmp_path):
    """A provider's copy may bring the complete marker before the files it vouches for."""
    into = modelhub.directory_for(tmp_path, BIG)
    into.mkdir(parents=True)
    (into / modelhub.COMPLETE_MARKER).write_text("1000\n")
    (into / "model.safetensors").write_bytes(b"w" * 400)
    assert not modelhub.is_complete(into)
    assert vllm_launch.complete_models(tmp_path) == []
    (into / "model.safetensors").write_bytes(b"w" * 1000)
    assert modelhub.is_complete(into) and vllm_launch.complete_models(tmp_path) == [into]


def test_a_marker_that_cannot_be_read_vouches_for_nothing(tmp_path):
    """Every marker the agent writes carries a size; an empty one is a copy cut short."""
    into = modelhub.directory_for(tmp_path, BIG)
    into.mkdir(parents=True)
    (into / "model.safetensors").write_bytes(b"w" * 1000)
    for unreadable in ("", "not a size"):
        (into / modelhub.COMPLETE_MARKER).write_text(unreadable)
        assert not modelhub.is_complete(into)


def test_an_upgraded_host_stops_its_older_launchers_engines_and_nothing_else(tmp_path):
    # On a host upgraded in place, the older launcher's engines still hold the cards; its list is
    # in the models directory. Only processes that are an engine by their own command line are
    # stopped — the list may as well be another machine's (the code review's finding).
    big = downloaded(tmp_path, BIG, 1000)
    processes = Processes()
    processes.alive.update({4242, 4343, 4444})
    (tmp_path / vllm_launch.PIDS_FILE).write_text("[4242, 4343, 4444]")
    lines = {
        # As the older launcher started them: an engine, and its router with the map beside the models.
        4242: f"/usr/bin/python3\x00/usr/local/bin/vllm\x00serve\x00{big}\x00--port\x008001".encode(),
        4343: b"/usr/sbin/sshd",
        4444: f"python3\x00/opt/gpm-agent.pyz\x00proxy\x00--upstreams\x00{tmp_path / vllm_launch.UPSTREAMS_FILE}".encode(),
    }
    processes.launch(tmp_path, cmdline=lines.get)
    assert (4242, signal.SIGTERM) in processes.killed and (4444, signal.SIGTERM) in processes.killed
    assert not any(pid == 4343 for pid, _ in processes.killed)
    assert not (tmp_path / vllm_launch.PIDS_FILE).exists()


# --- each model no longer than it goes (D146) ---

WHISPER = "openai/whisper-large-v3-turbo"
RERANKER = "BAAI/bge-reranker-base"


def with_files(directory, **files):
    """A model's own JSON files, by name (`config`, `tokenizer_config`, …)."""
    for name, body in files.items():
        (directory / f"{name}.json").write_text(json.dumps(body))
    return directory


# Whisper's own configuration states its decoder's length and no `max_position_embeddings`.
WHISPER_CONFIG = {"model_type": "whisper", "max_source_positions": 1500, "max_target_positions": 448}


def launch_asking(processes, models_dir, length, **kwargs):
    env = {"GPM_VLLM_MAX_NUM_SEQS": "8"}
    if length is not None:
        env["GPM_VLLM_MAX_MODEL_LEN"] = str(length)
    return vllm_launch.launch(
        models_dir, 8000, popen=processes.popen, kill=processes.kill, alive=lambda pid: False, env=env,
        probe_card=lambda: None, probe_devices=lambda env: [], agent="/var/run/gpm/gpm-agent.pyz",
        python="python3", **kwargs,
    )


def length_flag(argv):
    return argv[argv.index("--max-model-len") + 1] if "--max-model-len" in argv else None


def test_whisper_is_started_at_its_decoders_length_and_says_so(tmp_path):
    """vLLM refuses to start a model with a length above the one its configuration states, and
    the pool sends a text model's context to every process: Whisper would never start."""
    with_files(downloaded(tmp_path, WHISPER, 100), config=WHISPER_CONFIG)
    processes = Processes()
    started = launch_asking(processes, tmp_path, 8192)

    assert length_flag(processes.started[0]) == "448"
    assert started.plan["models"][WHISPER]["max_model_len_capped"] == {"asked": 8192, "applied": 448}
    assert vllm_launch.capped_lengths(tmp_path) == {WHISPER: {"asked": 8192, "applied": 448}}, \
        "recorded where the agent reads it"


def test_a_model_that_goes_further_than_the_pool_asked_gets_the_pools_number(tmp_path):
    with_files(downloaded(tmp_path, BIG, 100), config={"model_type": "qwen3", "max_position_embeddings": 131072})
    processes = Processes()
    started = launch_asking(processes, tmp_path, 8192)
    assert length_flag(processes.started[0]) == "8192"
    assert "max_model_len_capped" not in started.plan["models"][BIG]
    assert vllm_launch.capped_lengths(tmp_path) == {}


def test_a_model_built_around_a_text_model_is_held_to_the_text_models_length(tmp_path):
    with_files(downloaded(tmp_path, BIG, 100), config={
        "model_type": "gemma3", "text_config": {"model_type": "gemma3_text", "max_position_embeddings": 4096},
        "vision_config": {"max_position_embeddings": 999_999},
    })
    processes = Processes()
    launch_asking(processes, tmp_path, 8192)
    assert length_flag(processes.started[0]) == "4096"


@pytest.mark.parametrize("config", [None, {"model_type": "nomic_bert"}])
def test_a_model_that_states_no_length_gets_the_pools_number(tmp_path, config):
    """vLLM then takes whatever it is given, so the launcher has nothing to hold it to."""
    directory = downloaded(tmp_path, BIG, 100)  # with no config.json at all, or one without a length
    if config is not None:
        with_files(directory, config=config)
    processes = Processes()
    launch_asking(processes, tmp_path, 8192)
    assert [length_flag(argv) for argv in processes.started if "serve" in argv] == ["8192"]
    assert vllm_launch.capped_lengths(tmp_path) == {}


def test_without_the_pools_number_no_length_is_passed_at_all(tmp_path):
    """Absent means the engine's own default, as for every number the pool sends."""
    with_files(downloaded(tmp_path, WHISPER, 100), config=WHISPER_CONFIG)
    processes = Processes()
    started = launch_asking(processes, tmp_path, None)
    assert length_flag(processes.started[0]) is None
    assert "max_model_len_capped" not in started.plan["models"][WHISPER]


def test_behind_the_router_the_model_gets_its_own_length_on_every_copy(tmp_path):
    with_files(downloaded(tmp_path, WHISPER, 100), config=WHISPER_CONFIG)
    processes = Processes()
    launch_asking(processes, tmp_path, 8192, devices=["0", "1"])
    lengths = [length_flag(argv) for argv in processes.started if "serve" in argv]
    assert lengths == ["448", "448"], "a copy on each card, each at the decoder's length"


def test_a_refused_start_reports_no_lengths(tmp_path):
    with_files(downloaded(tmp_path, WHISPER, 19_000), config=WHISPER_CONFIG)
    processes = Processes()
    started = launch_asking(processes, tmp_path, 8192, card_bytes=20_000)
    assert started.refused and vllm_launch.capped_lengths(tmp_path) == {}


@pytest.mark.parametrize(("files", "expected"), [
    # The smallest stated length, wherever vLLM looks for one.
    ({"config": {"max_position_embeddings": 4096, "n_positions": 2048}}, 2048),
    ({"config": {"seq_length": 32768}}, 32768),
    # `model_max_length` stands as it is, even where another key says less (Command-R).
    ({"config": {"max_position_embeddings": 8192, "model_max_length": 131072}}, 131072),
    # Lengths that are not numbers are not lengths.
    ({"config": {"max_position_embeddings": "long", "max_seq_len": True}}, None),
    # A reranker's encoder is held to its tokenizer's own limit: 514 positions, 512 tokens.
    ({"config": {"architectures": ["XLMRobertaForSequenceClassification"],
                 "position_embedding_type": "absolute", "max_position_embeddings": 514},
      "tokenizer_config": {"model_max_length": 512}}, 512),
    # … and so is an embedding encoder …
    ({"config": {"architectures": ["BertModel"], "position_embedding_type": "absolute", "max_position_embeddings": 514},
      "tokenizer_config": {"model_max_length": 512}}, 512),
    # … and a sentence-transformers model, whatever its architecture …
    ({"config": {"architectures": ["SomeForCausalLM"], "position_embedding_type": "absolute",
                 "max_position_embeddings": 514},
      "tokenizer_config": {"model_max_length": 512},
      "modules": [{"idx": 0, "type": "sentence_transformers.models.Transformer", "path": ""},
                  {"idx": 1, "type": "sentence_transformers.models.Pooling", "path": "1_Pooling"}]}, 512),
    # … but only a model vLLM runs for pooling: one that generates is not held to it, absolute
    # positions or not — `…LMHeadModel` included, though it ends in `Model` …
    ({"config": {"architectures": ["SomeForCausalLM"], "position_embedding_type": "absolute",
                 "max_position_embeddings": 514},
      "tokenizer_config": {"model_max_length": 512}}, 514),
    ({"config": {"architectures": ["SomeLMHeadModel"], "position_embedding_type": "absolute",
                 "max_position_embeddings": 514},
      "tokenizer_config": {"model_max_length": 512}}, 514),
    ({"config": {"position_embedding_type": "absolute", "max_position_embeddings": 514},
      "tokenizer_config": {"model_max_length": 512}}, 514),
    # … and only an encoder with absolute positions, as vLLM does.
    ({"config": {"architectures": ["XLMRobertaForSequenceClassification"], "max_position_embeddings": 514},
      "tokenizer_config": {"model_max_length": 512}}, 514),
    # A sentence-transformers model's own `max_seq_length` replaces the rest outright.
    ({"config": {"max_position_embeddings": 512},
      "sentence_bert_config": {"max_seq_length": 256, "do_lower_case": False}}, 256),
    ({"config": {"max_position_embeddings": 512}, "sentence_bert_config": {"max_seq_length": 256}}, 512),
    # Rotary scaling, as vLLM counts it: multiplied by its factor …
    ({"config": {"max_position_embeddings": 4096,
                 "rope_scaling": {"type": "linear", "factor": 2.0}}}, 8192),
    # … from the length it was trained at, for yarn …
    ({"config": {"max_position_embeddings": 131072,
                 "rope_scaling": {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 32768}}},
     65536),
    # … and not at all where the stated length is already the scaled one.
    ({"config": {"max_position_embeddings": 131072, "rope_scaling": {"rope_type": "llama3", "factor": 8.0}}}, 131072),
    ({"config": {"model_type": "gemma3_text", "max_position_embeddings": 131072,
                 "rope_scaling": {"rope_type": "linear", "factor": 8.0}}}, 131072),
    # One scaling per kind of attention layer.
    ({"config": {"max_position_embeddings": 4096, "rope_parameters": {
        "full_attention": {"rope_type": "linear", "factor": 4.0},
        "sliding_attention": {"rope_type": "default"}}}}, 16384),
    ({"config": ["not", "a", "configuration"]}, None),
])
def test_a_models_own_length_is_read_as_vllm_reads_it(tmp_path, files, expected):
    directory = tmp_path / "model"
    directory.mkdir()
    with_files(directory, **files)
    assert vllm_launch.max_model_len_of(directory) == expected


# --- why an engine stopped, from its log ---


def test_the_reason_is_the_engines_own_exception_not_the_line_pointing_at_it(tmp_path):
    """Found live: all the pool heard was "Engine core initialization failed. See root cause
    above.", and the machine was gone before anyone could read what was above."""
    log = tmp_path / "engine.log"
    log.write_text(
        "(EngineCore_DP0 pid=95) ERROR 10-29 20:24:58 [core.py:946] EngineCore failed to start.\n"
        "(EngineCore_DP0 pid=95) ERROR 10-29 20:24:58 [core.py:946] Traceback (most recent call last):\n"
        '(EngineCore_DP0 pid=95) ERROR 10-29 20:24:58 [core.py:946]     raise ValueError(\n'
        "(EngineCore_DP0 pid=95) ERROR 10-29 20:24:58 [core.py:946] ValueError: No available memory for the cache blocks. Try increasing `gpu_memory_utilization` when initializing the engine.\n"
        "(APIServer pid=1) Traceback (most recent call last):\n"
        '(APIServer pid=1)   File "/usr/lib/python3/vllm/v1/engine/utils.py", line 900, in wait_for_engine_startup\n'
        "(APIServer pid=1)     raise RuntimeError(\n"
        "(APIServer pid=1) RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}\n"
    )
    assert vllm_launch.last_error_line(str(log)) == (
        "ValueError: No available memory for the cache blocks. Try increasing `gpu_memory_utilization` "
        "when initializing the engine."
    )


def test_a_pointer_is_reported_when_nothing_better_is_in_the_log(tmp_path):
    log = tmp_path / "engine.log"
    log.write_text("(APIServer pid=1) RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}\n")
    assert vllm_launch.last_error_line(str(log)).startswith("RuntimeError: Engine core initialization failed")


def test_a_reason_far_above_a_long_closing_traceback_is_still_found(tmp_path):
    log = tmp_path / "engine.log"
    log.write_text(
        "(EngineCore_DP0 pid=95) torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB.\n"
        + "(APIServer pid=1)   File \"/usr/lib/python3/somewhere.py\", line 1, in f\n" * 300
        + "(APIServer pid=1) RuntimeError: Engine core initialization failed. See root cause above.\n"
    )
    assert vllm_launch.last_error_line(str(log)).startswith("torch.OutOfMemoryError: CUDA out of memory")


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="known from /proc")
def test_a_process_that_exited_and_was_not_reaped_is_not_running():
    import sys

    from gpm_agent import platform as host_platform

    child = subprocess.Popen([sys.executable, "-c", "pass"])
    for _ in range(100):
        if Path(f"/proc/{child.pid}/stat").read_text().rpartition(")")[2].split()[0] == "Z":
            break
        time.sleep(0.05)
    try:
        assert host_platform.alive(child.pid) is False
    finally:
        child.wait()


def test_the_reason_is_this_starts_not_an_earlier_ones_in_the_same_log(tmp_path):
    log = tmp_path / "engine.log"
    log.write_text(
        f"{vllm_launch.RUN_MARKER} 2026-10-29 20:00:00\n"
        "(EngineCore_DP0 pid=95) torch.OutOfMemoryError: CUDA out of memory.\n"
        f"{vllm_launch.RUN_MARKER} 2026-10-29 20:05:00\n"
        "(EngineCore_DP0 pid=96) ERROR 10-29 20:05:30 [core.py:946] AssertionError\n"
        "(APIServer pid=2) RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}\n"
    )
    assert vllm_launch.last_error_line(str(log)) == "AssertionError"


def test_an_exception_named_only_exception_is_a_reason(tmp_path):
    log = tmp_path / "engine.log"
    log.write_text("(EngineCore_DP0 pid=95) Exception: the worker process died\n"
                   "(APIServer pid=2) RuntimeError: Engine core initialization failed. See root cause above.\n")
    assert vllm_launch.last_error_line(str(log)) == "Exception: the worker process died"


def test_a_sentence_ending_in_error_is_not_a_bare_exception(tmp_path):
    log = tmp_path / "engine.log"
    log.write_text("(APIServer pid=2) INFO this line merely ends in Error\n")
    assert vllm_launch.last_error_line(str(log)) == "INFO this line merely ends in Error"  # only the last resort


def test_each_start_is_marked_in_its_log(tmp_path):
    downloaded(tmp_path, BIG, 1000)
    processes = Processes()
    processes.launch(tmp_path)
    processes.launch(tmp_path)
    (engine,) = vllm_launch.read_record(tmp_path)["engines"]
    assert Path(engine["log"]).read_text().count(vllm_launch.RUN_MARKER) == 2


# --- only the models the agent holds (R4) ---


def test_with_models_from_only_the_models_it_names_are_started(tmp_path):
    """The agent names the models the pool told it to hold: one on disk that it no longer holds is
    not started beside them, taking its share of the card."""
    big = downloaded(tmp_path, BIG, 1000)
    downloaded(tmp_path, EMBED, 100)
    processes = Processes()
    started = processes.launch(tmp_path, only={big.name})
    assert [e["model"] for e in started.engines] == [BIG]
    assert set(started.plan["models"]) == {BIG} and started.skipped == []
    # Without it — a rented host's restart script — the first complete model on disk, the rest said.
    unnamed = processes.launch(tmp_path)
    assert len(unnamed.engines) == 1 and len(unnamed.skipped) == 1


@pytest.mark.parametrize("content", [
    "not json",
    '{"models": ["acme/chat"]}',
    "[1]",
    '["../../etc"]',
    '["acme/chat/extra"]',
    '["acme/.."]',
    '["acme/--trust-remote-code"]',
    '["acme/chat", "-x/y"]',
    '["' + "a" * 100 + "/" + "b" * 101 + '"]',
])
def test_models_from_names_only_model_repositories_or_nothing_starts(tmp_path, capsys, monkeypatch, content):
    """As strictly as the fetch names a model's directory (`modelhub.REPO_ID`): anything else in the
    file refuses the start, which the agent hears as a start that could not begin (exit 2)."""
    started = []
    monkeypatch.setattr(vllm_launch, "launch", lambda *args, **kwargs: started.append(kwargs) or vllm_launch.Started())
    named = tmp_path / "models.json"
    named.write_text(content)
    assert vllm_launch.run_verb("vllm-start", [
        "--models-dir", str(tmp_path / "models"), "--port", "8000", "--models-from", str(named)]) == 2
    assert started == [] and "--models-from" in capsys.readouterr().out


def test_models_from_chooses_among_the_directories_the_fetch_made(tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(vllm_launch, "launch", lambda *args, **kwargs: started.append(kwargs) or vllm_launch.Started())
    named = tmp_path / "models.json"
    named.write_text(json.dumps([BIG, EMBED]))
    assert vllm_launch.run_verb("vllm-start", [
        "--models-dir", str(tmp_path / "models"), "--port", "8000", "--models-from", str(named)]) == 0
    assert started[-1]["only"] == {modelhub.directory_for(tmp_path, BIG).name, modelhub.directory_for(tmp_path, EMBED).name}
    assert vllm_launch.run_verb("vllm-start", [
        "--models-dir", str(tmp_path / "models"), "--port", "8000", "--models-from", str(tmp_path / "missing.json")]) == 2
    assert vllm_launch.run_verb("vllm-start", ["--models-dir", str(tmp_path / "models"), "--port", "8000"]) == 0
    assert started[-1]["only"] is None, "every complete model, as before"


# --- stopping an engine and everything it started (R9) ---


@pytest.mark.parametrize("leader_stops", [False, True], ids=["nothing-stops-when-asked", "the-leader-alone-stops"])
def test_a_stop_ends_each_engine_with_its_own_processes_and_waits_until_they_are_gone(tmp_path, leader_stops):
    """An engine leads a session of its own, and vLLM's workers are in its process group: signalled
    alone, the engine's leader ends and its workers keep the card — also where the leader ends when
    asked and a worker does not. Once made to end, they are waited for, so the next start does not
    size its cache from memory they still hold."""
    import contextlib
    import os
    import sys
    import threading

    from gpm_agent import platform as host_platform

    models = tmp_path / "models"
    model = downloaded(models, BIG, 10)
    engine = tmp_path / "bin" / "vllm"
    engine.parent.mkdir()
    # An engine with a worker that will not stop when asked.
    engine.write_text(
        f"#!{sys.executable}\n"
        "import signal, subprocess, sys, time\n"
        + ("" if leader_stops else "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n")
        + "worker = subprocess.Popen([sys.executable, '-c', "
        "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)'])\n"
        "print(worker.pid, flush=True)\n"
        "time.sleep(120)\n"
    )
    engine.chmod(0o755)
    leader = subprocess.Popen([str(engine), "serve", str(model), "--port", "8001"], stdout=subprocess.PIPE,
                              text=True, start_new_session=True)
    worker = int(leader.stdout.readline())
    # On the machine the system reaps what the launcher started; here the test does.
    threading.Thread(target=leader.wait, daemon=True).start()
    state = vllm_launch.state_dir_for(models)
    state.mkdir()
    (state / vllm_launch.PIDS_FILE).write_text(json.dumps([leader.pid]))
    try:
        assert vllm_launch.stop(models, grace_s=0.5) == [leader.pid]
        assert not host_platform.alive(leader.pid) and not host_platform.alive(worker), "gone when the stop returns"
    finally:
        for pid in (worker, leader.pid):
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)


def test_a_group_left_only_with_processes_nobody_reaps_has_ended(tmp_path):
    """In a container whose first process never reaps, an engine and its workers end as zombies,
    which still answer a signal to their group: read from /proc, they have ended, and nothing waits
    on them."""
    proc = tmp_path / "proc"

    def process(pid, state, group):
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "stat").write_text(f"{pid} (vllm serve (x)) {state} 1 {group} {group} 0 -1\n")

    (proc / "self").mkdir(parents=True)
    (proc / "self" / "stat").write_text("1 (python) R 0 1 1 0 -1\n")
    process(4001, "Z", 4001)
    process(4002, "Z", 4001)
    process(5000, "S", 5000)  # another group
    assert vllm_launch._group_gone(4001, proc=proc)
    process(4003, "S", 4001)  # a worker still running
    assert not vllm_launch._group_gone(4001, proc=proc)
