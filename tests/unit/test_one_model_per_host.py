"""One model per host (D89): a machine holds one model of the pool's set — the one its `models`
names, or the first it can serve — and the pool covers its set with a host per model. A
0.3 GB embedding model stays off a card rented for a 26 B one. A hosted API is not a machine,
and may serve several.
"""

import pytest
from gpm_server.config import PoolConfig

BIG, SMALL, EMBED = "gemma4:26b", "gemma4:e4b", "nomic-embed-text"


def config(**overrides):
    pool = {"name": "test", "model_set": [BIG, SMALL, EMBED]}
    pool.update(overrides.pop("pool", {}))
    base = {
        "pool": pool,
        "auth": {"app_keys": ["k"]},
        "engine": "ollama",
        "hosts": [{
            "id": "local-1", "kind": "local", "workers": 1,
            "transport": {"type": "http", "base_url": "http://127.0.0.1:1"},
        }],
    }
    base.update(overrides)
    return PoolConfig.model_validate(base)


def rented(**overrides):
    base = {
        "provider": "fake", "engine": "ollama", "workers": 2, "capabilities": ["cuda"],
        "offer_policy": {"min_disk_gb": 10, "max_all_in_hourly": 0.60}, "bidding": {"premium": 0.02},
    }
    base.update(overrides)
    return base


# --- one model a host ---


def _host(host_id, models=None, port=1, **extra):
    entry = {"id": host_id, "kind": "local", "workers": 1,
             "transport": {"type": "http", "base_url": f"http://127.0.0.1:{port}"}, **extra}
    if models is not None:
        entry["models"] = models
    return entry


def test_a_host_holds_the_one_model_it_names():
    cfg = config(hosts=[_host("gpu-1", [BIG]), _host("cheap-1", [SMALL], 2), _host("embed-1", [EMBED], 3)])
    assert [cfg.models_held_by(h) for h in cfg.hosts] == [[BIG], [SMALL], [EMBED]]


def test_a_host_naming_two_models_is_refused_in_words():
    with pytest.raises(ValueError, match="names 2 models .*but a host holds one model: give it one in `models`, "
                                         "and add a host for each of the others"):
        config(hosts=[_host("gpu-1", [BIG]), _host("cheap-1", [SMALL, EMBED], 2)])


def test_a_hosted_api_may_name_several_models():
    cfg = config(
        catalog={SMALL: {"variants": [{"tag": "small-api", "engine": "openai-api", "requires": ["hosted:x"],
                                       "price": {"input": 1.0, "output": 2.0}}]},
                 EMBED: {"variants": [{"tag": "embed-api", "engine": "openai-api", "requires": ["hosted:x"],
                                       "price": {"input": 1.0, "output": 2.0}}]}},
        pool={"bursts": {"hosted": {"budget": {"per_day": 1.0}}}},
        hosts=[_host("gpu-1", [BIG]),
               {"id": "api", "kind": "hosted", "engine": "openai-api", "workers": 4, "capabilities": ["hosted:x"],
                "models": [SMALL, EMBED],
                "transport": {"type": "https", "base_url": "https://api.example.com/v1", "bearer_env": "X_KEY"}}],
    )
    assert cfg.models_held_by(cfg.hosts[1]) == [SMALL, EMBED]


def test_a_host_that_declares_nothing_takes_the_first_model_it_can_serve():
    """Stable across restarts and explainable in one sentence — rather than left to chance."""
    cfg = config(
        hosts=[{"id": "gpu-1", "kind": "local", "workers": 1,
                "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}],
        rented=rented(),
    )
    assert cfg.models_held_by(cfg.hosts[0]) == [BIG]


def test_rented_hosts_can_be_bought_for_only_the_models_that_justify_the_price():
    """The money decision: a 0.3 GB embedding model does not need the card rented for a 26 B
    one, so the pool rents for the big model and serves the rest from machines it has."""
    cfg = config(
        hosts=[_host("laptop", [SMALL]), _host("embedder", [EMBED], 2)],
        rented=rented(models=[BIG]),
    )
    assert cfg.rented.models == [BIG]


# --- what is refused, and when ---


def test_a_model_no_host_would_hold_is_refused_at_load():
    """The only symptom otherwise is a 503 for that one model, long after the pool looked
    healthy — and nothing would say why."""
    with pytest.raises(ValueError, match="would be held by none"):
        config(
            hosts=[{"id": "gpu-1", "kind": "local", "workers": 1, "models": [BIG],
                    "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}],
        )


def test_renting_covers_what_configured_hosts_do_not():
    config(
        hosts=[{"id": "gpu-1", "kind": "local", "workers": 1, "models": [BIG],
                "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}],
        rented=rented(),
    )


def test_renting_for_one_model_does_not_cover_the_others():
    with pytest.raises(ValueError, match="would be held by none"):
        config(
            hosts=[{"id": "gpu-1", "kind": "local", "workers": 1, "models": [BIG],
                    "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}],
            rented=rented(models=[BIG]),
        )


def test_a_host_out_of_service_is_still_its_models_home_and_says_what_has_no_host():
    """Out of service is for a while, back with one click, so the file is still whole (D113) —
    but nothing in service holds those models, and the pool says so rather than pretending."""
    cfg = config(
        hosts=[
            {"id": "gpu-1", "kind": "local", "workers": 1, "models": [BIG],
             "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}},
            _host("off", [SMALL], 2, disabled=True),
            _host("off-too", [EMBED], 3, disabled=True),
        ],
    )
    assert set(cfg.models_without_a_host_in_service()) == {SMALL, EMBED}


def test_a_model_outside_the_pools_set_is_a_typo_worth_naming():
    with pytest.raises(ValueError, match="not in the pool's set"):
        config(
            hosts=[{"id": "gpu-1", "kind": "local", "workers": 1, "models": ["gemma4:31b"],
                    "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}],
            rented=rented(),
        )


def test_a_host_declaring_no_models_at_all_is_refused():
    with pytest.raises(ValueError, match="could serve nothing"):
        config(
            hosts=[{"id": "gpu-1", "kind": "local", "workers": 1, "models": [],
                    "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}],
            rented=rented(),
        )


def test_a_host_asked_for_a_build_its_platform_cannot_run_is_refused():
    with pytest.raises(ValueError, match="no build of them is one it can serve"):
        config(
            catalog={BIG: {"variants": [{"tag": "gemma4:26b-mlx", "requires": ["apple-silicon"]}]}},
            hosts=[{"id": "cuda-1", "kind": "local", "workers": 1, "models": [BIG],
                    "capabilities": ["cuda"],
                    "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}],
            # Rented hosts rent for the others, so the configured host is the only problem.
            rented=rented(models=[SMALL, EMBED]),
        )


# --- the engine (D90) ---


def test_an_engine_that_serves_one_model_per_process_holds_a_hosts_one_model():
    cfg = config(
        engine="vllm",
        hosts=[{"id": "gpu-1", "kind": "local", "workers": 1, "models": [BIG],
                "transport": {"type": "http", "base_url": "http://127.0.0.1:1"}}],
        # An image built for this engine (D92). `rented.models` is what the pool may rent
        # *for* — each host it buys is given one of them (D94).
        rented=rented(engine="vllm", image="vastai/vllm:v0.29.0-cuda-12.9", models=[SMALL, EMBED]),
    )
    assert cfg.engine == "vllm" and cfg.models_held_by(cfg.hosts[0]) == [BIG]


def test_rented_hosts_with_no_build_of_a_model_they_rent_for_are_refused():
    """Otherwise the host is prepared for nothing and called ready holding nothing — a model
    never served however many machines are bought for it (D98)."""
    with pytest.raises(ValueError, match="no build of"):
        config(
            catalog={BIG: {"variants": [{"tag": "gemma4:26b", "engine": "ollama"}]}},
            hosts=[_host("laptop", [BIG]), _host("small", [SMALL], 2), _host("embed", [EMBED], 3)],
            rented=rented(engine="vllm", image="vastai/vllm:v0.29.0-cuda-12.9", models=[BIG]),
        )
