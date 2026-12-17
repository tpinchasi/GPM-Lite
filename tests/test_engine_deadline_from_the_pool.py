"""An engine's own deadline follows the pool's wait for the model on that machine (D324).

The router tells every engine the pool runs how long a request may run there (`X-GPM-Run-Limit-S`)
— its own end by the rule its wait is read by, and 5 s more, so its answer is the one given — and
never tells a provider anything.

Fake engines and a fake provider. No model, no GPU, no network.
"""

from __future__ import annotations

import pytest
from fakes.fake_hosted_api import KEY as PROVIDER_KEY
from fakes.fake_hosted_api import FakeHostedApi
from fakes.fake_ollama import inference_seen
from fakes.harness import BackgroundLoop, EngineSpec, ServerHandle, pool_harness
from gpm_server import run_limits
from test_whole_answer_wait import learned, ran

MODEL = "m1"
HEADER = run_limits.RUN_LIMIT_HEADER
GB = 10**9


def chat(model=MODEL, stream=False):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": stream}


def one_engine(floor=0.5, first_run=3600.0, limits=None, **kwargs):
    settings = {"first_run_wait_s": first_run, **({"max_run_s": limits} if limits is not None else {})}
    return pool_harness(
        [EngineSpec(id="local-1", resident={MODEL}, workers=2)],
        model_set=[MODEL], upstream_read_timeout_s=floor, pool_settings=settings, **kwargs)


def told(pool, host="local-1"):
    """What the engine was told of the last request it was sent: how long it may run."""
    (_, _, headers) = inference_seen(pool.engines[host].fake)[-1]
    return headers.get(HEADER)


def asked(pool, stream=False, model=MODEL):
    with pool.client() as client:
        answer = client.post("/api/chat", json=chat(model, stream))
    assert answer.status_code == 200, answer.text
    return told(pool)


# --- what the engine is told, case by case ---


def test_a_whole_answer_with_no_limit_set_tells_the_engine_its_learned_wait_and_a_little_more():
    with one_engine(floor=0.5) as pool:
        ran(pool, 2.0)
        learned(pool)  # the router waits 6 s
        assert asked(pool) == "11", "6 s and 5 s more"


def test_a_build_never_run_here_tells_the_engine_its_wait_learned_elsewhere():
    with one_engine(floor=0.5) as pool:
        ran(pool, 3.0, host="elsewhere-1")
        learned(pool)  # 9 s, learned on another host
        assert asked(pool) == "14"


def test_a_build_never_run_anywhere_tells_the_engine_its_first_run_wait():
    with one_engine(first_run=42.0) as pool:
        learned(pool)
        assert asked(pool) == "47"


def test_a_wait_in_part_of_a_second_is_told_in_whole_seconds_rounded_up():
    with one_engine(floor=0.2) as pool:
        ran(pool, 0.31)
        learned(pool)  # 0.93 s
        assert asked(pool) == "6"


@pytest.mark.parametrize("stream", [False, True])
def test_a_limit_set_on_the_model_is_told_whole_answer_or_stream(stream):
    with one_engine(limits={MODEL: 30}) as pool:
        assert asked(pool, stream) == "35"


@pytest.mark.parametrize("stream", [False, True])
def test_a_limit_set_on_the_hosts_entry_wins_and_is_told(stream):
    with pool_harness(
        [EngineSpec(id="local-1", resident={MODEL}, workers=2)], model_set=[MODEL],
        pool_settings={"max_run_s": {MODEL: 30}},
        host_overrides={"local-1": {"models": [{"name": MODEL, "max_run_s": 20}]}},
    ) as pool:
        assert asked(pool, stream) == "25"


def test_a_stream_with_no_limit_set_is_told_none_however_long_a_whole_answer_would_wait():
    """The router bounds a stream by how long it may stay silent and never by a total (D321): an
    engine is told it has no deadline of the pool's, so its own longest (7 days) — never its own
    10 minutes, which would cut a long stream the router still reads."""
    with one_engine(floor=0.5) as pool:
        ran(pool, 2.0)
        learned(pool)
        assert asked(pool, stream=True) == "none"


def test_a_model_left_unlimited_is_told_its_wait_whole_and_none_streamed():
    with one_engine(floor=0.5, first_run=60.0, limits={MODEL: "unlimited"}) as pool:
        assert asked(pool) == "65", "no limit: a whole answer's wait is its first run's, as D321 says"
        assert asked(pool, stream=True) == "none"


def test_a_wait_with_no_end_is_told_none_and_the_request_still_answered():
    """`upstream_read_timeout_s` has no bound of its own: a floor of `.inf` makes every learned or
    first-run wait unending, which the engine is told as its longest — never a failed request."""
    with one_engine(floor=float("inf")) as pool:
        assert asked(pool) == "none"


def test_an_apps_own_header_never_reaches_the_engine_the_pools_does():
    with one_engine(first_run=42.0) as pool, pool.client() as client:
        assert client.post("/api/chat", json=chat(), headers={"X-GPM-Run-Limit-S": "1"}).status_code == 200
        assert told(pool) == "47"


# --- never to a provider ---


@pytest.fixture
def provider():
    loop = BackgroundLoop()
    fake = FakeHostedApi()
    server = ServerHandle(fake.app, loop)
    yield fake, server.base_url
    server.stop()
    loop.stop()


@pytest.mark.parametrize("stream", [False, True])
def test_a_provider_is_never_told_how_long_a_request_may_run(monkeypatch, provider, stream):
    fake, url = provider
    monkeypatch.setenv("TEST_HOSTED_KEY", PROVIDER_KEY)
    catalog = {"llama": {"variants": [{"tag": "llama:7b", "engine": "ollama"}]},
               "claude": {"variants": [{"tag": "provider-claude", "engine": "openai-api",
                                        "price": {"input": 3.0, "output": 15.0}}]}}
    with pool_harness(
        [EngineSpec(id="box", resident={"llama:7b"})], model_set=["llama", "claude"], catalog=catalog,
        extra_hosts=[{"id": "provider", "kind": "hosted", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1", "bearer_env": "TEST_HOSTED_KEY"}}],
        pool_settings={"max_run_s": {"claude": 60, "llama": 60},
                       "bursts": {"hosted": {"after_s": 30, "budget": {"per_day": 1.0}}}},
    ) as pool, pool.client() as client:
        pool.reprobe()
        for model in ("claude", "llama"):
            answer = client.post("/v1/chat/completions", json=chat(model, stream))
            assert answer.status_code == 200, answer.text
        sent = [seen for seen in fake.seen if seen.get("path") == "/v1/chat/completions"][-1]
        assert sent["body"]["model"] == "provider-claude"
        assert not any(name.startswith("x-gpm") for name in sent["headers"]), sent["headers"]
        assert told(pool, "box") == "65", "the pool's own machine is told, in the same pool"
