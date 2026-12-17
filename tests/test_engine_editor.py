"""Switching rented hosts' engine from the console, in one write (D98).

It sits on the Rented capacity screen. It is one change because it cannot be
several: an engine switched without its builds, images or start command is a configuration that
rents machines which can never serve, and the load-time checks refuse every half-way state. The
file stays the source of truth, edited in place with every comment kept (D51).

Against a file shaped like a real pool's: comments, Apple-silicon builds, machines of its own, and an
`engine_start` written for Ollama; each machine holds one model. Nothing here rents or spends.
"""

import textwrap

import httpx
import pytest
import yaml
from fakes.harness import BackgroundLoop, ServerHandle
from gpm_server.config import load_config
from gpm_server.db import Database
from gpm_server.supervisor import Supervisor
from gpm_server.supervisor.control import create_control_app

ADMIN_KEY = "gpmx_editor_admin"
BIG, SMALL, EMBED = "gemma4:26b", "gemma4:e4b", "nomic-embed-text:latest"
BIG_REPO, SMALL_REPO, EMBED_REPO = (
    "nvidia/Gemma-4-26B-A4B-NVFP4", "google/gemma-4-E4B-it", "nomic-ai/nomic-embed-text-v1.5",
)
VLLM_IMAGES = [
    {"image": "vastai/vllm:v0.29.0-cuda-13.0", "min_driver": "580", "note": "newest"},
    {"image": "vastai/vllm:v0.29.0-cuda-12.9", "min_driver": "550"},
]
OLLAMA_START = "nohup ollama serve >/var/log/ollama.log 2>&1 &"

POOL_YAML = textwrap.dedent(
    f"""
    pool:
      name: editor
      model_set: ["{EMBED}", "{SMALL}", "{BIG}"]
      probe_interval_s: 3600

    auth:
      admin_keys: ["{ADMIN_KEY}"]
      app_keys: ["gpma_editor_app"]

    engine: ollama

    # Logical names. The laptop serves the MLX build, a CUDA host the standard one.
    catalog:
      {SMALL}:
        variants:
          - {{ tag: "{SMALL}-mlx", requires: [apple-silicon], runtime_class: apple-mlx }}
          - {{ tag: "{SMALL}" }}
      {BIG}:
        variants:
          - {{ tag: "{BIG}-mlx", requires: [apple-silicon], runtime_class: apple-mlx }}
          - {{ tag: "{BIG}" }}

    hosts:
      - id: laptop
        kind: local
        capabilities: [apple-silicon]
        workers: 3
        residency: on_demand   # this laptop is used for other work
        models: ["{SMALL}"]
        transport: {{ type: http, base_url: "http://127.0.0.1:1" }}
      - id: studio
        kind: local
        capabilities: [apple-silicon]
        models: ["{BIG}"]
        transport: {{ type: http, base_url: "http://127.0.0.1:2" }}
      - id: desk
        kind: local
        models: ["{EMBED}"]
        transport: {{ type: http, base_url: "http://127.0.0.1:3" }}

    limits: {{ max_rented_hosts: 1, max_hourly_burn: 2.00 }}

    rented:
      provider: fake
      engine: ollama
      # The provider's own build of the same engine.
      image: vastai/ollama:0.34.2
      # Vast's ssh launch mode replaces the image's entrypoint, so the engine is started here.
      engine_start: "{OLLAMA_START}"
      capabilities: [cuda]
      offer_policy: {{ min_disk_gb: 10, max_all_in_hourly: 0.60 }}
    """
).strip()


@pytest.fixture
def pool(tmp_path):
    config_path = tmp_path / "pool.yaml"
    config_path.write_text(POOL_YAML + f"\nrequest_log: {tmp_path / 'gpm.sqlite3'}\n")
    loop = BackgroundLoop()
    database = Database(tmp_path / "gpm.sqlite3")
    supervisor = Supervisor(load_config(config_path), database, config_path=str(config_path))
    server = ServerHandle(create_control_app(supervisor, supervisor.config), loop)
    try:
        yield supervisor, server.base_url, config_path
    finally:
        server.stop()
        loop.stop()
        database.close()


def patch(url, body):
    with httpx.Client(base_url=url, headers={"Authorization": f"Bearer {ADMIN_KEY}"}, timeout=30) as http:
        return http.patch("/pool/config/engine", json=body)


VLLM_ONE_PER_HOST = {
    "rented_engine": "vllm",
    "rented_models": [BIG],
    "builds": {BIG: BIG_REPO},
    "images": VLLM_IMAGES,
    "engine_start": "",
}


# --- to vLLM ---


def test_switching_rented_hosts_to_vllm_one_model_each(pool):
    supervisor, url, path = pool
    answer = patch(url, VLLM_ONE_PER_HOST)
    assert answer.status_code == 200, answer.text

    written = yaml.safe_load(path.read_text())
    assert "models_per_host" not in written["pool"]
    assert written["rented"]["engine"] == "vllm"
    assert written["rented"]["models"] == [BIG]
    assert written["rented"]["engine_start"] is None, "vLLM's own start"
    assert [i["image"] for i in written["rented"]["images"]] == [i["image"] for i in VLLM_IMAGES]

    # And the running supervisor took it: the change is live, not only on disk.
    assert supervisor.config.rented_engine() == "vllm"


def test_existing_builds_are_marked_as_the_pools_own_engines(pool):
    """A build written before the pool ran two engines names none, so any engine may be offered
    it — and a vLLM host would try to fetch `gemma4:e4b` from a model hub, where no such
    repository exists."""
    _, url, path = pool
    assert patch(url, VLLM_ONE_PER_HOST).status_code == 200
    catalog = yaml.safe_load(path.read_text())["catalog"]
    assert [(v["tag"], v["engine"]) for v in catalog[BIG]["variants"]] == [
        (f"{BIG}-mlx", "ollama"), (BIG, "ollama"), (BIG_REPO, "vllm"),
    ]
    assert all(v["engine"] == "ollama" for v in catalog[SMALL]["variants"])
    # The MLX build keeps what it required and how it is labelled.
    mlx = catalog[BIG]["variants"][0]
    assert mlx["requires"] == ["apple-silicon"] and mlx["runtime_class"] == "apple-mlx"


def test_every_comment_in_the_file_survives(pool):
    _, url, path = pool
    before = path.read_text()
    assert patch(url, VLLM_ONE_PER_HOST).status_code == 200
    after = path.read_text()
    comments = [line.strip() for line in before.splitlines() if line.strip().startswith("#")]
    comments += ["# this laptop is used for other work"]
    for comment in comments:
        assert comment in after, comment


def test_a_model_to_rent_for_with_no_build_for_the_engine_is_refused(pool):
    """Otherwise a host bought for it is prepared for nothing and called ready holding nothing."""
    supervisor, url, path = pool
    before = path.read_text()
    answer = patch(url, VLLM_ONE_PER_HOST | {"rented_models": [BIG, SMALL]})
    assert answer.status_code == 400
    assert "no build of" in answer.json()["detail"] and SMALL in answer.json()["detail"]
    assert path.read_text() == before, "nothing written"
    assert supervisor.config.rented_engine() == "ollama", "nothing changed"


def test_keeping_the_ollama_start_command_with_vllm_is_refused(pool):
    """It would start the wrong server inside the right image."""
    _, url, _ = pool
    answer = patch(url, VLLM_ONE_PER_HOST | {"engine_start": OLLAMA_START})
    assert answer.status_code == 400
    assert "starts 'ollama'" in answer.json()["detail"]


def test_a_model_with_no_catalog_entry_gains_one_keeping_the_name_it_is_served_under(pool):
    supervisor, url, path = pool
    answer = patch(url, VLLM_ONE_PER_HOST | {"rented_models": [EMBED], "builds": {EMBED: EMBED_REPO}})
    assert answer.status_code == 200, answer.text
    written = yaml.safe_load(path.read_text())
    assert written["rented"]["models"] == [EMBED]
    assert [(v["tag"], v["engine"]) for v in written["catalog"][EMBED]["variants"]] == [
        (EMBED, "ollama"), (EMBED_REPO, "vllm"),
    ]


# --- and back ---


def test_switching_back_to_ollama_rents_for_the_whole_set_again(pool):
    supervisor, url, path = pool
    assert patch(url, VLLM_ONE_PER_HOST).status_code == 200
    answer = patch(url, {
        "rented_engine": "ollama", "rented_models": None,
        "images": [], "image": "vastai/ollama:0.34.2", "engine_start": OLLAMA_START,
    })
    assert answer.status_code == 200, answer.text

    written = yaml.safe_load(path.read_text())
    assert written["rented"]["engine"] == "ollama"
    assert written["rented"]["models"] is None
    assert written["rented"]["images"] == []
    assert written["rented"]["engine_start"] == OLLAMA_START
    assert supervisor.config.rented_engine() == "ollama"


# --- what is refused before anything is written ---


@pytest.mark.parametrize("body, words", [
    ({"rented_engine": "tgi"}, "rented_engine must be one of"),
    # A host holds one model: there is no placement left to choose.
    (VLLM_ONE_PER_HOST | {"placement": "declared"}, "holds one model"),
])
def test_an_engine_the_pool_does_not_know_or_a_placement_is_refused(pool, body, words):
    _, url, path = pool
    before = path.read_text()
    answer = patch(url, body)
    assert answer.status_code == 400 and words in answer.json()["detail"], answer.text
    assert path.read_text() == before


def test_the_status_carries_what_the_editor_starts_from(pool):
    _, url, _ = pool
    with httpx.Client(base_url=url, headers={"Authorization": f"Bearer {ADMIN_KEY}"}, timeout=30) as http:
        status = http.get("/pool/status").json()
    engine = status["engine"]
    assert engine["rented"] == "ollama" and engine["engine_start"] == OLLAMA_START
    assert engine["image"] == "vastai/ollama:0.34.2" and engine["rented_models"] is None
    assert set(engine["available"]) >= {"ollama", "vllm"}
    assert all("engine" in variant for variant in status["catalog"][BIG])


def test_what_an_image_carries_is_kept_through_the_editor(pool):
    """An image said to decode audio (D146) stays said so when the console saves the engine:
    dropped, the next host rented for speech would have no image to start from."""
    supervisor, url, path = pool
    images = [{**VLLM_IMAGES[0], "capabilities": ["audio-decoding"]}, VLLM_IMAGES[1]]
    answer = patch(url, {**VLLM_ONE_PER_HOST, "images": images})
    assert answer.status_code == 200, answer.text
    written = yaml.safe_load(path.read_text())["rented"]["images"]
    assert written[0]["capabilities"] == ["audio-decoding"] and "capabilities" not in written[1]
    with httpx.Client(base_url=url, headers={"Authorization": f"Bearer {ADMIN_KEY}"}, timeout=30) as http:
        shown = http.get("/pool/status").json()["engine"]["images"]
    assert [i["capabilities"] for i in shown] == [["audio-decoding"], []]
