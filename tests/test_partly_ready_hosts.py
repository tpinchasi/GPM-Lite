"""The router sends a model only where that model can be served (D277).

A machine holds one model: while it cannot serve it — not on disk, or a pinned build not loaded —
the host stays `preparing`, says why, and requests for the model go to another host that has it.
No request ever fetches or loads it (D39, D272).

Everything runs against fake engines in-process: no GPU, no network, no model.
"""

from __future__ import annotations

import json

from fakes.fake_ollama import inference_seen
from fakes.harness import EngineSpec, pool_harness
from gpm_server.models import Host
from gpm_server.supervisor import agents

ADMIN = "gpmx_partly_admin"
GB = 10**9


def declared(models: dict[str, list]) -> dict:
    """Each host names its one model."""
    return {"host_overrides": {host: {"models": names} for host, names in models.items()}}


def chat(pool, model):
    with pool.client() as http:
        return http.post("/api/chat", json={"model": model, "messages": [{"role": "user", "content": "hi"}],
                                            "stream": False})


def models_seen(fake) -> list[str]:
    return [json.loads(body).get("model") for _, body, _ in inference_seen(fake)]


# --- readiness and routing, per model ---


def test_a_model_not_ready_on_one_host_is_served_by_another_that_has_it():
    with pool_harness(
        [EngineSpec(id="mac", resident=set(), available=set(), kind="local", residency="on_demand"),
         EngineSpec(id="box", resident={"video"}, kind="fixed-remote")],
        model_set=["video"], **declared({"mac": ["video"], "box": ["video"]}),
    ) as pool:
        assert pool.supervisor.hosts["mac"].state.value == "preparing"
        response = chat(pool, "video")
        assert response.status_code == 200, response.text
        assert response.headers["X-GPM-Host"] == "box", "the local host is first in line, but not for video"


def test_a_pinned_model_on_disk_but_not_loaded_is_not_routed_while_the_loaded_one_is():
    """A pinned build serves only while loaded: the host that has it loaded serves it, and a request
    never makes the other's engine load it (D39, D272)."""
    with pool_harness(
        [EngineSpec(id="box", resident=set(), available={"b"}),
         EngineSpec(id="desk", resident={"a"}, kind="fixed-remote")],
        model_set=["a", "b"], **declared({"box": ["b"], "desk": ["a"]}),
    ) as pool:
        host = pool.supervisor.hosts["box"]
        assert host.state.value == "preparing"
        assert chat(pool, "a").status_code == 200
        assert chat(pool, "b").status_code == 503
        fake = pool.engines["box"].fake
        assert "b" not in fake.resident and models_seen(fake) == []


def test_a_host_with_no_model_ready_stays_preparing_and_says_why():
    with pool_harness(
        [EngineSpec(id="mac", resident=set(), available=set(), residency="on_demand")],
        model_set=["voice"], **declared({"mac": ["voice"]}),
    ) as pool:
        host = pool.supervisor.hosts["mac"]
        assert host.state.value == "preparing"
        assert "not on disk" in host.last_error and "voice" in host.last_error
        assert chat(pool, "voice").status_code == 503


# --- the router's own view ---


def test_the_router_serves_a_model_only_where_one_of_its_builds_is_servable():
    variant = type("V", (), {})
    a, b = variant(), variant()
    a.tag, b.tag = "a:1", "b:1"
    host = Host(host_id="mac", kind="local", priority=0, capabilities=frozenset(), client=None, workers=[],
                variants={"a": (a,), "b": (b,)}, literal_variants={"a:1": a, "b:1": b},
                resident=frozenset(), available=frozenset({"a:1"}), residency="on_demand")
    assert host.serves("a") and host.serves("a:1")
    assert not host.serves("b") and host.holds_unready("b")
    assert not host.holds_unready("a") and not host.holds_unready("not-held")


# --- what the host shows ---


def test_the_words_for_a_model_not_ready_come_from_its_agent_first():
    pulling = {"models": [{"tag": "video", "pulling": {"completed_bytes": 7 * GB, "total_bytes": 34_200_000_000}}]}
    assert agents.model_not_ready_words(pulling, "video", on_disk=False, on_demand=True) == "downloading 7.0 of 34.2 GB"
    failed = {"models": [{"tag": "video", "error": "the hub refused it", "attempts": 3}]}
    assert agents.model_not_ready_words(failed, "video", on_disk=False, on_demand=True).startswith(
        "failed — the hub refused it (tried 3 times")
    assert agents.model_not_ready_words(None, "video", on_disk=False, on_demand=True) == "not on disk"
    assert agents.model_not_ready_words(None, "video", on_disk=True, on_demand=False) == "on disk, not loaded yet"
