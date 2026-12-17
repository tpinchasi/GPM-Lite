"""The route a request took (workloads.md §14): every answer says where it came from
(`X-GPM-Route`), and the request log and the stats keep it.

The supervisor stopped and the tables set by hand — `laptop` is the shared workload's own
computer, `office` a machine the operator owns elsewhere, `rented` the workload `research`'s,
`provider` a hosted API (a fake). Nothing here spends money.
"""

import time

import httpx
import pytest
from fakes.fake_hosted_api import KEY, FakeHostedApi
from fakes.harness import APP_KEY, BackgroundLoop, EngineSpec, ServerHandle, pool_harness
from gpm_client import PoolClient
from gpm_server.stats import Stats
from gpm_server.supervisor.workloads import parse_policy
from gpm_server.workload_store import Workload, WorkloadStore

MODEL = "m1"
PRICE = {"input": 3.0, "output": 15.0}
BURST = {"budget": {"per_day": 5.0}, "after_s": 0}


@pytest.fixture
def provider():
    loop = BackgroundLoop()
    fake = FakeHostedApi(models=("provider-m1",))
    server = ServerHandle(fake.app, loop)
    yield fake, server.base_url
    server.stop()
    loop.stop()


@pytest.fixture
def pool(monkeypatch, provider):
    _, url = provider
    monkeypatch.setenv("TEST_HOSTED_KEY", KEY)
    catalog = {MODEL: {"variants": [{"tag": MODEL, "engine": "ollama"},
                                    {"tag": "provider-m1", "engine": "openai-api", "price": PRICE}]}}
    hosted = {"id": "provider", "kind": "hosted", "workers": 4,
              "transport": {"type": "http", "base_url": f"{url}/v1", "bearer_env": "TEST_HOSTED_KEY"}}
    with pool_harness(
        [EngineSpec(id="laptop", resident={MODEL}, workers=4),
         EngineSpec(id="office", kind="fixed-remote", resident={MODEL}, workers=4),
         EngineSpec(id="rented", resident={MODEL}, workers=1, chunk_delay_s=2.0)],
        model_set=[MODEL], catalog=catalog, extra_hosts=[hosted],
    ) as harness:
        harness.reprobe()
        harness.stop_supervisor()
        # A machine rented for the workload, as the supervisor publishes one.
        set_host(harness, "rented", workload="research", kind="rented-on-demand")
        yield harness


def set_host(pool, host_id, *, workload=None, state=None, burst=None, kind=None):
    pool.database.execute(
        "UPDATE hosts SET workload = ?, state = COALESCE(?, state), burst = COALESCE(?, burst), "
        "kind = COALESCE(?, kind), updated_at = ? WHERE host_id = ?",
        (workload, state, None if burst is None else int(burst), kind, time.time() + 1, host_id),
    )
    pool.loop.run(pool.state.registry.refresh())


def add_workload(pool, bursts, *, state="serving", name="research", may_borrow=True):
    store = WorkloadStore(pool.database)
    now = time.time()
    store.create(Workload(
        name=name, model=MODEL, builds={MODEL: MODEL}, latency_s=20, parallel=1, kind="roi",
        lease_id=f"lease-{name}", state=state, workers_per_host=1, hosts_at_start=1,
        plan={"may_borrow": may_borrow}, created_at=now, updated_at=now, policy=parse_policy({"bursts": bursts}),
    ))
    _, key = store.mint_key(name)
    pool.loop.run(pool.state.registry.refresh())
    return store, key


def ask(pool, key, *, stream=False, **headers):
    sent = {"Authorization": f"Bearer {key}",
            **{f"X-GPM-{name.replace('_', '-').title()}": value for name, value in headers.items()}}
    return httpx.post(f"{pool.url}/v1/chat/completions", timeout=30, headers=sent,
                      json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "stream": stream})


def test_the_shared_workloads_machine_answers_as_steady_shared(pool):
    answer = ask(pool, APP_KEY)
    assert answer.status_code == 200 and answer.headers["x-gpm-route"] == "steady/shared"


def test_a_burst_host_answers_as_when_full(pool):
    _, key = add_workload(pool, {"rented": {"max_hosts": 1, "budget": {"per_day": 1.0}}})
    set_host(pool, "rented", workload="research", burst=True)
    answer = ask(pool, key)
    assert answer.headers["x-gpm-route"] == "when_full/rented"


def test_the_log_and_the_stats_keep_the_route(pool):
    _, key = add_workload(pool, {})
    assert ask(pool, key).status_code == 200
    assert ask(pool, APP_KEY).status_code == 200
    rows = pool.wait_for_log(2)
    mine = next(r for r in rows if r["workload"] == "research")
    assert mine["route"] == "steady/rented"
    shared = next(r for r in rows if r["workload"] is None)
    assert shared["route"] == "steady/shared"
    stats = Stats(pool.database, lambda: pool.config)
    stats.roll_up()
    now = time.time()
    by_route = stats.query(now - 3600, now + 3600, by="route")
    assert {s["label"] for s in by_route["series"]} == {"steady/rented", "steady/shared"}
    assert any("from when the pool began recording it" in note for note in by_route["notes"])
    with pytest.raises(ValueError, match="a host or provider filter does not apply"):
        stats.query(now - 3600, now + 3600, by="route", filters={"host": "laptop"})


def test_the_pools_status_lists_no_request_options(pool):
    status = httpx.get(f"{pool.url}/pool/status", headers={"Authorization": f"Bearer {APP_KEY}"}).json()
    assert "options" not in status


def test_a_request_asking_to_be_kept_off_some_machines_is_refused_not_served_anywhere(pool, provider):
    fake, _ = provider
    for header in ({"keep_on": "owned"}, {"priority": "batch"}):
        answer = ask(pool, APP_KEY, **header)
        assert answer.status_code == 400 and answer.json()["reason"] == "option_not_honoured", header
    assert fake.seen == [], "nothing reached the hosted API"
    assert all(r["outcome"] == "rejected" for r in pool.wait_for_log(2))


def test_the_sdk_reads_the_route(pool):
    _, key = add_workload(pool, {})
    with PoolClient(pool.url, key) as client:
        reply = client.chat(MODEL, [{"role": "user", "content": "hi"}])
        assert reply.route == "steady/rented"
