"""Choosing the models a machine of the operator's own holds, from the console (D260).

An operator chooses which models a host of their own loads or supports. Until now three
places in the file were edited by hand — a catalog entry, the pool's set and the host's own list —
and forgetting one had the file refused. `PUT /pool/config/hosts/{id}/models` writes all three in
one change, through validate → plan → apply, in place (D51); `GET` is the panel's view.

Against a real file; nothing here rents, downloads or spends.
"""

import textwrap

import httpx
import pytest
import yaml
from fakes.harness import BackgroundLoop, ServerHandle
from gpm_server.config import load_config
from gpm_server.db import Database
from gpm_server.supervisor import Supervisor
from gpm_server.supervisor.agents import AgentView
from gpm_server.supervisor.control import create_control_app

ADMIN_KEY = "gpmx_models_admin"
APP_KEY = "gpma_models_app"


#: Machines of other engines, where each machine names what it holds.
MACHINES_OF_OTHER_ENGINES = """- id: gpu-box
            kind: local
            engine: vllm
            models: [chat-small]
            transport: { type: http, base_url: "http://127.0.0.1:3" }"""


def pool_file(rented: bool = False) -> str:
    text = textwrap.dedent(
        f"""
        pool:
          name: machines
          model_set: [chat-small, embedder, big-chat, provider-chat]   # the shared set
          probe_interval_s: 3600

        auth:
          admin_keys: ["{ADMIN_KEY}"]
          app_keys: ["{APP_KEY}"]

        catalog:
          # a chat model with a build for each engine
          chat-small:
            variants:
              - {{ tag: "chat-small:8b", engine: ollama, size_gb: 5.2 }}
              - {{ tag: "Org/Chat-Small-8B", engine: vllm, size_gb: 16.4 }}
          embedder:
            variants:
              - {{ tag: "embedder:v1", engine: ollama, serves: [embed], size_gb: 0.3 }}
          big-chat:
            variants:
              - {{ tag: "big-chat:70b", engine: ollama, size_gb: 42.0 }}
              - {{ tag: "provider-big", engine: openai-api, price: {{ input: 1.0, output: 2.0 }} }}
          provider-chat:
            variants:
              - {{ tag: "provider-chat", engine: openai-api, price: {{ input: 1.0, output: 2.0 }} }}

        hosts:
          - id: laptop
            kind: local
            engine: ollama
            workers: 2   # measured
            models: [chat-small]   # what it holds
            transport: {{ type: http, base_url: "http://127.0.0.1:1" }}
          - id: desk
            kind: local
            engine: ollama
            models: [embedder]
            transport: {{ type: http, base_url: "http://127.0.0.1:2" }}
          {MACHINES_OF_OTHER_ENGINES}
          - id: provider
            kind: hosted
            transport: {{ type: https, base_url: "https://hosted.example/v1", bearer_env: GPM_TEST_HOSTED_KEY }}
        """
    ).strip()
    if rented:
        text += textwrap.dedent(
            """

            rented:
              provider: fake
              engine: ollama
              models: [big-chat]
              offer_policy: { min_disk_gb: 10, max_all_in_hourly: 0.60 }
            """
        ).rstrip()
    return text


def serve(tmp_path, text):
    config_path = tmp_path / "pool.yaml"
    config_path.write_text(text + f"\nrequest_log: {tmp_path / 'gpm.sqlite3'}\n")
    loop = BackgroundLoop()
    database = Database(tmp_path / "gpm.sqlite3")
    supervisor = Supervisor(load_config(config_path), database, config_path=str(config_path))
    server = ServerHandle(create_control_app(supervisor, supervisor.config), loop)
    return supervisor, server, loop, database, config_path


@pytest.fixture
def pool(tmp_path, monkeypatch, request):
    monkeypatch.setenv("GPM_TEST_HOSTED_KEY", "not-a-real-key")
    rented = getattr(request, "param", False)
    supervisor, server, loop, database, path = serve(tmp_path, pool_file(rented))
    try:
        yield supervisor, server.base_url, path
    finally:
        server.stop()
        loop.stop()
        database.close()


def admin(url, key=ADMIN_KEY):
    return httpx.Client(base_url=url, headers={"Authorization": f"Bearer {key}"}, timeout=30)


def written(path):
    return yaml.safe_load(path.read_text())


def hosts_in(path):
    return {h["id"]: h for h in written(path)["hosts"]}


# --- the panel's view ---


def test_the_view_says_what_a_machine_holds_what_it_could_add_and_where_to_find_more(pool):
    supervisor, url, path = pool
    with admin(url) as http:
        view = http.get("/pool/config/hosts/laptop/models").json()
    assert view["engine"] == "ollama" and view["residency"] == "pinned"
    (held,) = view["models"]
    assert held["name"] == "chat-small"
    assert held["build"]["tag"] == "chat-small:8b" and held["build"]["size_gb"] == 5.2
    assert held["state"] == "not here yet"
    # The catalog's other models this engine can run — each as the build it would serve; never a
    # model only a hosted API serves.
    offered = {c["name"]: c["build"]["tag"] for c in view["candidates"]}
    assert offered == {"embedder": "embedder:v1", "big-chat": "big-chat:70b"}
    # Ollama builds come from its library; nothing about the machine is known without an agent.
    assert view["sources"]["library"] and not view["sources"]["hub"]
    assert view["machine"]["known"] is False

    with admin(url) as http:
        vllm = http.get("/pool/config/hosts/gpu-box/models").json()
    assert vllm["sources"]["hub"] and not vllm["sources"]["library"]
    assert vllm["models"][0]["build"]["tag"] == "Org/Chat-Small-8B"
    assert vllm["candidates"] == [], "no other model has a vLLM build"


def test_the_view_reads_the_agents_facts_and_its_model_report(pool):
    supervisor, url, path = pool
    supervisor.hosts["laptop"].agent = AgentView(True, facts={
        "memory": {"total_bytes": 48_000_000_000, "available_bytes": 20_000_000_000},
        "accelerators": [{"kind": "apple-silicon", "memory_bytes": 48_000_000_000, "unified": True}],
        "disk": {"path": "~/.ollama", "free_bytes": 100_000_000_000},
    }, models={"residency": "pinned", "models": [
        {"tag": "chat-small:8b", "on_disk": False, "loaded": False, "size_bytes": None,
         "pulling": {"completed_bytes": 1_000_000_000, "total_bytes": 5_000_000_000}},
    ]})
    with admin(url) as http:
        view = http.get("/pool/config/hosts/laptop/models").json()
    assert view["machine"] == {"known": True, "memory_total_bytes": 48_000_000_000,
                               "memory_available_bytes": 20_000_000_000, "card_memory_bytes": None,
                               "disk_free_bytes": 100_000_000_000}
    (held,) = view["models"]
    assert held["state"] == "downloading" and held["completed"] == 1_000_000_000 and held["total"] == 5_000_000_000


MIB = 1024 * 1024
INSTINCT = {"kind": "rocm", "name": "AMD Instinct MI300X", "memory_bytes": 196288 * MIB, "unified": False,
            "pci_address": "0000:c1:00.0", "device_id": "0x74a1", "memory_used_bytes": 283 * MIB, "target": "gfx942"}
RADEON = {"kind": "rocm", "name": "AMD card 1002:744c", "memory_bytes": 24560 * MIB, "unified": False,
          "pci_address": "0000:03:00.0", "device_id": "0x744c", "memory_used_bytes": 1215 * MIB}
PROCESSOR_GRAPHICS = {"kind": "rocm", "name": "AMD Radeon 780M Graphics", "memory_bytes": 512 * MIB,
                      "unified": False, "pci_address": "0000:c5:00.0", "device_id": "0x15bf"}
NVIDIA = {"kind": "cuda", "name": "NVIDIA RTX 6000 Ada Generation", "memory_bytes": 49140 * MIB, "unified": False}


@pytest.mark.parametrize("cards, largest", [
    ([INSTINCT], 196288 * MIB),
    ([RADEON], 24560 * MIB),
    ([RADEON, INSTINCT], 196288 * MIB),              # two AMD cards: the larger
    ([PROCESSOR_GRAPHICS], 512 * MIB),               # a processor's graphics alone: what it has, however little
    ([NVIDIA, PROCESSOR_GRAPHICS], 49140 * MIB),     # beside an NVIDIA card
    ([{**RADEON, "memory_bytes": None}], None),      # a card whose memory the kernel did not say
])
def test_the_view_reads_an_amd_cards_memory_as_any_cards(pool, cards, largest):
    """A card's own memory is the same fact whoever made the card (D302): the largest among the
    machine's cards, with no least size and nothing read from a card's kind or name."""
    supervisor, url, path = pool
    supervisor.hosts["laptop"].agent = AgentView(True, facts={
        "memory": {"total_bytes": 64_000_000_000, "available_bytes": 50_000_000_000},
        "accelerators": cards, "capabilities": sorted({card["kind"] for card in cards}),
        "disk": {"path": "~/.ollama", "free_bytes": 100_000_000_000},
    })
    with admin(url) as http:
        view = http.get("/pool/config/hosts/laptop/models").json()
    assert view["machine"]["card_memory_bytes"] == largest


def test_a_model_on_disk_on_an_on_demand_machine_is_on_disk_not_loading(pool):
    supervisor, url, path = pool
    with admin(url) as http:
        assert http.put("/pool/config/hosts/laptop/models", json={"residency": "on_demand"}).status_code == 200
    # As its agent says it — the One host screen asks the engine too, and the fake address answers nothing.
    supervisor.hosts["laptop"].agent = AgentView(True, facts={}, models={"residency": "on_demand", "models": [
        {"tag": "chat-small:8b", "on_disk": True, "loaded": False}]})
    with admin(url) as http:
        (held,) = http.get("/pool/config/hosts/laptop/models").json()["models"]
        detail = http.get("/pool/hosts/laptop").json()
    assert held["state"] == "on disk" and "first use" in held["detail"]
    assert detail["models"][0]["state"] == "on disk", "the One host screen says the same"


# --- adding ---


def test_a_model_from_the_catalog_takes_the_hosts_place_in_its_list_in_place(pool):
    supervisor, url, path = pool
    with admin(url) as http:
        answer = http.put("/pool/config/hosts/laptop/models", json={"models": ["big-chat"]})
    assert answer.status_code == 200, answer.text
    assert hosts_in(path)["laptop"]["models"] == ["big-chat"]
    assert written(path)["pool"]["model_set"] == ["chat-small", "embedder", "big-chat", "provider-chat"], \
        "already in the set, and gpu-box still holds chat-small"
    text = path.read_text()
    assert "workers: 2   # measured" in text and "# a chat model with a build for each engine" in text, "comments kept"
    assert "# the shared set" in text
    said = " ".join(c["detail"] for c in answer.json()["changes"])
    assert "laptop" in said and "big-chat" in said
    assert supervisor.config.models_held_by(next(h for h in supervisor.config.hosts if h.id == "laptop")) == ["big-chat"]


def test_a_build_new_to_the_pool_joins_the_catalog_the_set_and_the_host_in_one_write(pool):
    supervisor, url, path = pool
    with admin(url) as http:
        answer = http.put("/pool/config/hosts/laptop/models", json={
            "models": ["coder"],
            "add": [{"name": "coder", "tag": "coder:14b", "engine": "ollama", "size_gb": 9.0}],
        })
    assert answer.status_code == 200, answer.text
    file = written(path)
    assert file["catalog"]["coder"] == {"variants": [{"tag": "coder:14b", "engine": "ollama", "size_gb": 9.0}]}
    assert file["pool"]["model_set"][-1] == "coder"
    assert hosts_in(path)["laptop"]["models"] == ["coder"]
    assert "# a chat model with a build for each engine" in path.read_text()


def test_a_hub_build_for_a_vllm_machine_carries_what_it_serves(pool):
    supervisor, url, path = pool
    with admin(url) as http:
        answer = http.put("/pool/config/hosts/gpu-box/models", json={
            "models": ["speech"],
            "add": [{"name": "speech", "tag": "Org/Speech-Large", "engine": "vllm", "size_gb": 3.1,
                     "serves": ["transcribe"]}],
        })
    assert answer.status_code == 200, answer.text
    assert written(path)["catalog"]["speech"]["variants"] == [
        {"tag": "Org/Speech-Large", "engine": "vllm", "size_gb": 3.1, "serves": ["transcribe"]}]


def test_plan_only_writes_nothing_and_answers_the_version_it_planned_from(pool):
    supervisor, url, path = pool
    before = path.read_text()
    with admin(url) as http:
        answer = http.put("/pool/config/hosts/laptop/models", json={
            "models": ["coder"], "plan_only": True,
            "add": [{"name": "coder", "tag": "coder:14b", "engine": "ollama"}],
        })
    assert answer.status_code == 200, answer.text
    assert path.read_text() == before
    plan = answer.json()
    assert plan["version"] and any("coder" in c["detail"] for c in plan["changes"])
    # A write based on that plan, after the file changed, is refused rather than written blind.
    path.write_text(before.replace("workers: 2", "workers: 3"))
    with admin(url) as http:
        stale = http.put("/pool/config/hosts/laptop/models", json={
            "models": ["big-chat"], "plan_version": plan["version"]})
    assert stale.status_code == 409 and stale.json()["error"] == "stale_plan"


# --- removing ---


def test_a_model_another_host_holds_leaves_only_this_hosts_list(pool):
    supervisor, url, path = pool
    with admin(url) as http:
        answer = http.put("/pool/config/hosts/laptop/models", json={"models": ["embedder"]})
    assert answer.status_code == 200, answer.text
    assert hosts_in(path)["laptop"]["models"] == ["embedder"]
    assert "chat-small" in written(path)["pool"]["model_set"], "gpu-box still holds it"
    assert "chat-small" in written(path)["catalog"]


def test_a_model_nothing_else_holds_leaves_the_set_and_its_catalog_entry_in_the_same_write(pool):
    supervisor, url, path = pool
    with admin(url) as http:
        plan = http.put("/pool/config/hosts/desk/models", json={"models": ["big-chat"], "plan_only": True}).json()
        answer = http.put("/pool/config/hosts/desk/models", json={"models": ["big-chat"]})
    assert answer.status_code == 200, answer.text
    said = " ".join(c["detail"] for c in plan["changes"])
    assert "model set changes" in said and "embedder" in said, said
    file = written(path)
    assert "embedder" not in file["pool"]["model_set"]
    assert "embedder" not in file["catalog"], "the file refuses an entry for a model outside the set"
    assert hosts_in(path)["desk"]["models"] == ["big-chat"]
    assert "# a chat model with a build for each engine" in path.read_text()


def test_a_model_a_hosted_api_serves_stays_in_the_set(pool):
    supervisor, url, path = pool
    with admin(url) as http:
        assert http.put("/pool/config/hosts/laptop/models", json={"models": ["big-chat"]}).status_code == 200
        answer = http.put("/pool/config/hosts/laptop/models", json={"models": ["chat-small"]})
    assert answer.status_code == 200, answer.text
    assert "big-chat" in written(path)["pool"]["model_set"], "the hosted API has a build of it"
    assert "big-chat" in written(path)["catalog"]


@pytest.mark.parametrize("pool", [True], indirect=True)
def test_a_model_rented_hosts_hold_stays_in_the_set(pool):
    supervisor, url, path = pool
    with admin(url) as http:
        assert http.put("/pool/config/hosts/laptop/models", json={"models": ["big-chat"]}).status_code == 200
        assert http.put("/pool/config/hosts/laptop/models", json={"models": ["chat-small"]}).status_code == 200
    assert written(path)["rented"]["models"] == ["big-chat"]
    assert "big-chat" in written(path)["pool"]["model_set"]


# --- residency ---


def test_residency_is_toggled_and_the_plan_says_what_it_means(pool):
    supervisor, url, path = pool
    with admin(url) as http:
        answer = http.put("/pool/config/hosts/laptop/models", json={"residency": "on_demand"})
        assert answer.status_code == 200, answer.text
        assert hosts_in(path)["laptop"]["residency"] == "on_demand"
        assert any(c["kind"] == "host_residency" for c in answer.json()["changes"])
        assert http.put("/pool/config/hosts/laptop/models", json={"residency": "pinned"}).status_code == 200
    assert hosts_in(path)["laptop"]["residency"] == "pinned"
    assert hosts_in(path)["laptop"]["models"] == ["chat-small"], "the list is left as it was"


def test_each_model_is_pinned_or_on_demand_on_its_own(pool):
    """Pinned is a choice per model, not per engine, in the console too (D278). A model held
    otherwise than its machine is written `{name, residency}`; back to the machine's way, a plain
    name again, so it follows the machine when that changes."""
    supervisor, url, path = pool
    with admin(url) as http:
        plan = http.put("/pool/config/hosts/laptop/models",
                        json={"model_residency": {"chat-small": "on_demand"}, "plan_only": True})
        assert plan.status_code == 200, plan.text
        assert any(c["kind"] == "model_residency" for c in plan.json()["changes"]), plan.json()
        assert hosts_in(path)["laptop"]["models"] == ["chat-small"], "a plan writes nothing"

        answer = http.put("/pool/config/hosts/laptop/models", json={"model_residency": {"chat-small": "on_demand"}})
        assert answer.status_code == 200, answer.text
        assert hosts_in(path)["laptop"]["models"] == [{"name": "chat-small", "residency": "on_demand"}]
        assert "residency" not in hosts_in(path)["laptop"], "the machine's own is left as it was"
        view = {m["name"]: (m["residency"], m["residency_said"])
                for m in http.get("/pool/config/hosts/laptop/models").json()["models"]}
        assert view == {"chat-small": ("on_demand", True)}

        # The machine made on demand alone: the model's own entry stays, and is still said to be its
        # own — it would not follow the machine back (found in review).
        assert http.put("/pool/config/hosts/laptop/models", json={"residency": "on_demand"}).status_code == 200
        (held,) = http.get("/pool/config/hosts/laptop/models").json()["models"]
        assert held["residency"] == "on_demand" and held["residency_said"] is True
        assert http.put("/pool/config/hosts/laptop/models", json={"residency": "pinned"}).status_code == 200

        assert http.put("/pool/config/hosts/laptop/models",
                        json={"model_residency": {"chat-small": "pinned"}}).status_code == 200
        assert hosts_in(path)["laptop"]["models"] == ["chat-small"], "held as the machine says: a plain name"

        # The machine made on demand, its model kept pinned, in one write.
        answer = http.put("/pool/config/hosts/laptop/models",
                          json={"residency": "on_demand", "model_residency": {"chat-small": "pinned"}})
        assert answer.status_code == 200, answer.text
    laptop = hosts_in(path)["laptop"]
    assert laptop["residency"] == "on_demand"
    assert laptop["models"] == [{"name": "chat-small", "residency": "pinned"}]
    assert next(h for h in supervisor.config.hosts if h.id == "laptop").residency_of("chat-small") == "pinned"


def test_a_models_residency_is_refused_in_words(pool):
    supervisor, url, path = pool
    before = path.read_text()
    cases = [
        ("laptop", {"model_residency": {"embedder": "on_demand"}}, 400, "not_held", "not one of 'laptop'"),
        ("laptop", {"model_residency": {"chat-small": "sometimes"}}, 400, "bad_residency", "pinned"),
        ("laptop", {"model_residency": {}}, 400, "bad_residency", "on_demand"),
        ("laptop", {"model_residency": ["chat-small"]}, 400, "bad_residency", "name"),
        ("laptop", {"models": ["embedder"], "model_residency": {"chat-small": "on_demand"}}, 400, "not_held", "chat-small"),
    ]
    with admin(url) as http:
        for host, body, status, error, words in cases:
            answer = http.put(f"/pool/config/hosts/{host}/models", json=body)
            assert answer.status_code == status, (body, answer.text)
            assert answer.json()["error"] == error and words in answer.json()["detail"], (body, answer.text)
    assert path.read_text() == before


# --- refused, in words ---


def test_refusals_are_said_in_words_and_nothing_is_written(pool):
    supervisor, url, path = pool
    before = path.read_text()
    cases = [
        ({"models": []}, 400, "no_models", "holds one model"),
        ({"models": ["chat-small", "big-chat"]}, 400, "one_model", "holds one model"),
        ({"models": ["nobody-knows"]}, 400, "unknown_model", "not in the pool"),
        ({"models": ["x"], "add": [{"name": "x", "tag": "Org/X", "engine": "vllm"}]},
         400, "wrong_engine", "runs ollama"),
        ({"models": ["embedder"], "add": [{"name": "embedder", "tag": "other-embedder:v2", "engine": "ollama"}]},
         409, "already_built", "under a name of its own"),
        ({"residency": "sometimes"}, 400, "bad_residency", "pinned"),
        ({}, 400, "bad_request", "models"),
    ]
    with admin(url) as http:
        for body, status, error, words in cases:
            answer = http.put("/pool/config/hosts/laptop/models", json=body)
            assert answer.status_code == status, (body, answer.text)
            assert answer.json()["error"] == error and words in answer.json()["detail"], (body, answer.text)
    assert path.read_text() == before


def test_a_machine_sent_two_models_is_refused_in_words(pool):
    """A machine holds one model: two sent are refused before anything is planned, saying so and
    what to do instead — the file is left as it was."""
    supervisor, url, path = pool
    before = path.read_text()
    with admin(url) as http:
        answer = http.put("/pool/config/hosts/laptop/models", json={"models": ["chat-small", "big-chat"]})
    assert answer.status_code == 400 and answer.json()["error"] == "one_model", answer.text
    detail = answer.json()["detail"]
    assert "holds one model" in detail and "chat-small" in detail and "big-chat" in detail
    assert "add a host" in detail
    assert path.read_text() == before


def test_the_files_own_rules_still_refuse_with_their_reason(pool):
    """A model no build of which the machine's engine serves is refused by the file's own check —
    here, gpu-box (vLLM) asked to hold a model whose builds are Ollama's."""
    supervisor, url, path = pool
    before = path.read_text()
    with admin(url) as http:
        answer = http.put("/pool/config/hosts/gpu-box/models", json={"models": ["embedder"]})
    assert answer.status_code == 400 and answer.json()["error"] == "invalid_config", answer.text
    assert "gpu-box" in answer.json()["detail"] and "embedder" in answer.json()["detail"]
    assert path.read_text() == before


def test_not_for_rented_or_hosted_hosts_nor_without_the_admin_key(pool):
    supervisor, url, path = pool
    with admin(url) as http:
        hosted = http.put("/pool/config/hosts/provider/models", json={"models": ["provider-chat"]})
        assert hosted.status_code == 400 and hosted.json()["error"] == "hosted_host"
        assert "Providers" in hosted.json()["detail"]
        assert http.get("/pool/config/hosts/provider/models").status_code == 400
        assert http.get("/pool/config/hosts/nowhere/models").status_code == 404
    with admin(url, APP_KEY) as http:
        assert http.get("/pool/config/hosts/laptop/models").status_code in (401, 403)
        assert http.put("/pool/config/hosts/laptop/models", json={"residency": "on_demand"}).status_code in (401, 403)
    with httpx.Client(base_url=url) as http:
        assert http.put("/pool/config/hosts/laptop/models", json={"residency": "on_demand"}).status_code == 401
    assert "residency" not in hosts_in(path)["laptop"]


def test_a_rented_host_is_refused_with_where_it_is_managed(pool):
    supervisor, url, path = pool

    class Fleet:
        hosts = {"rented-1": object()}

    supervisor.fleet = Fleet()
    try:
        with admin(url) as http:
            answer = http.put("/pool/config/hosts/rented-1/models", json={"models": ["chat-small"]})
    finally:
        supervisor.fleet = None
    assert answer.status_code == 400 and answer.json()["error"] == "rented_host"
    assert "Rented capacity" in answer.json()["detail"]


def test_the_last_catalog_entry_leaving_leaves_an_empty_catalog_the_file_still_reads(tmp_path):
    text = textwrap.dedent(
        f"""
        pool:
          name: small
          model_set: [named, "plain:7b"]
          probe_interval_s: 3600

        auth:
          admin_keys: ["{ADMIN_KEY}"]
          app_keys: ["{APP_KEY}"]

        catalog:
          named:   # the only entry
            variants:
              - {{ tag: "named:3b", engine: ollama }}

        hosts:
          - id: box
            kind: local
            engine: ollama
            models: [named]
            transport: {{ type: http, base_url: "http://127.0.0.1:1" }}
          - id: spare   # holds plain:7b throughout
            kind: local
            engine: ollama
            models: ["plain:7b"]
            transport: {{ type: http, base_url: "http://127.0.0.1:2" }}
        """
    ).strip()
    supervisor, server, loop, database, path = serve(tmp_path, text)
    try:
        with admin(server.base_url) as http:
            answer = http.put("/pool/config/hosts/box/models", json={"models": ["plain:7b"]})
    finally:
        server.stop()
        loop.stop()
        database.close()
    assert answer.status_code == 200, answer.text
    file = written(path)
    assert file["pool"]["model_set"] == ["plain:7b"] and not file["catalog"]
    assert hosts_in(path)["box"]["models"] == ["plain:7b"]
    load_config(path)


#: A second machine for `small_pool`, holding plain:7b throughout.
SPARE = """
  - id: spare
    kind: local
    engine: ollama
    models: ["plain:7b"]
    transport: { type: http, base_url: "http://127.0.0.1:2" }"""


def small_pool(catalog: str = "", models: str = '"plain:7b"', engine: str = "ollama", spare: bool = False) -> str:
    """One machine, `box`, holding `models`; with `spare`, a second holding plain:7b throughout."""
    text = textwrap.dedent(
        f"""
        pool:
          name: small
          model_set: [{models}{', "plain:7b"' if spare else ""}]
          probe_interval_s: 3600

        auth:
          admin_keys: ["{ADMIN_KEY}"]
          app_keys: ["{APP_KEY}"]
        {catalog}
        hosts:
          - id: box
            kind: local
            engine: {engine}
            models: [{models}]
            transport: {{ type: http, base_url: "http://127.0.0.1:1" }}
        """
    ).strip()
    return text + SPARE if spare else text


@pytest.fixture
def small(tmp_path):
    made = []

    def start(text):
        supervisor, server, loop, database, path = serve(tmp_path, text)
        made.append((server, loop, database))
        return supervisor, server.base_url, path

    yield start
    for server, loop, database in made:
        server.stop()
        loop.stop()
        database.close()


def test_a_first_catalog_entry_is_written_so_the_panel_can_take_it_out_again(small):
    """A file with no catalog gets one an entry to a line: written whole on one line, as a first
    entry is, it could never be edited again in place — found by the review."""
    supervisor, url, path = small(small_pool())
    with admin(url) as http:
        added = http.put("/pool/config/hosts/box/models", json={
            "models": ["coder:14b"], "add": [{"name": "coder:14b", "tag": "coder:14b", "engine": "ollama"}]})
        assert added.status_code == 200, added.text
        assert "\ncatalog:\n  coder:14b: " in path.read_text()
        # The next model in its place takes the first entry out again.
        second = http.put("/pool/config/hosts/box/models", json={
            "models": ["writer"], "add": [{"name": "writer", "tag": "writer:3b", "engine": "ollama"}]})
    assert second.status_code == 200, second.text
    file = written(path)
    assert list(file["catalog"]) == ["writer"] and file["pool"]["model_set"] == ["writer"]


def test_after_the_catalog_empties_the_next_entry_can_be_taken_out_too(small):
    catalog = 'catalog:\n          named:\n            variants:\n              - { tag: "named:3b", engine: ollama }\n'
    supervisor, url, path = small(small_pool(catalog, models="named", spare=True))
    with admin(url) as http:
        assert http.put("/pool/config/hosts/box/models", json={"models": ["plain:7b"]}).status_code == 200
        assert http.put("/pool/config/hosts/box/models", json={
            "models": ["coder"], "add": [{"name": "coder", "tag": "coder:14b", "engine": "ollama"}]}).status_code == 200
        removed = http.put("/pool/config/hosts/box/models", json={"models": ["plain:7b"]})
    assert removed.status_code == 200, removed.text
    assert not written(path)["catalog"] and written(path)["pool"]["model_set"] == ["plain:7b"]


def test_a_catalog_key_written_in_quotes_is_taken_out(small):
    catalog = 'catalog:\n          "quoted:7b":   # written in quotes\n            variants:\n              - { tag: "quoted:7b-q4", engine: ollama }\n'
    supervisor, url, path = small(small_pool(catalog, models='"quoted:7b"', spare=True))
    with admin(url) as http:
        answer = http.put("/pool/config/hosts/box/models", json={"models": ["plain:7b"]})
    assert answer.status_code == 200, answer.text
    assert "quoted:7b" not in written(path)["catalog"] and written(path)["pool"]["model_set"] == ["plain:7b"]


def test_two_builds_of_a_model_for_one_engine_in_one_request_are_refused(small):
    supervisor, url, path = small(small_pool())
    with admin(url) as http:
        answer = http.put("/pool/config/hosts/box/models", json={"models": ["c"], "add": [
            {"name": "c", "tag": "c:1b", "engine": "ollama"}, {"name": "c", "tag": "c:2b", "engine": "ollama"}]})
    assert answer.status_code == 400 and "two builds" in answer.json()["detail"]


def test_a_machine_whose_agent_chooses_its_engine_shows_its_builds_and_sends_new_ones_to_the_file(small, monkeypatch):
    monkeypatch.setenv("GPM_TEST_AGENT_KEY", "not-a-real-key")
    catalog = ('catalog:\n          both:\n            variants:\n              - { tag: "both:8b", engine: ollama }\n'
               '              - { tag: "Org/Both-8B", engine: vllm }\n')
    text = small_pool(catalog, models="both", engine="auto").replace(
        'transport: { type: http, base_url: "http://127.0.0.1:1" }',
        'transport: { type: http, base_url: "http://127.0.0.1:1" }\n    agent: { url: "http://127.0.0.1:5", bearer_env: GPM_TEST_AGENT_KEY }')
    supervisor, url, path = small(text)
    with admin(url) as http:
        view = http.get("/pool/config/hosts/box/models").json()
        refused = http.put("/pool/config/hosts/box/models", json={
            "models": ["n"], "add": [{"name": "n", "tag": "Org/N", "engine": "vllm"}]})
    (held,) = view["models"]
    assert held["build"] is not None and held["state"] == "not here yet", held
    assert not view["sources"]["typed"] and "Configuration screen" in view["sources"]["elsewhere"]
    assert refused.status_code == 400 and refused.json()["error"] == "engine_chosen_by_agent"


def test_a_model_a_running_workload_serves_does_not_leave_the_set(pool, monkeypatch):
    supervisor, url, path = pool
    before = path.read_text()

    class Running:
        name, models = "night-batch", ("embedder",)

    monkeypatch.setattr(supervisor.workloads.store, "active", lambda: [Running()])
    with admin(url) as http:
        refused = http.put("/pool/config/hosts/desk/models", json={"models": ["big-chat"]})
    assert refused.status_code == 409 and refused.json()["error"] == "workload_serves_it"
    assert "night-batch" in refused.json()["detail"]
    assert path.read_text() == before
