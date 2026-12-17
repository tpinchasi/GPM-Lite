"""A workload of several models (D118): each model with its own target and its own
answers at once, on a group of hosts per model — a machine holds one model — behind one key,
one lease and one budget.

The real supervisor, router and control API over one database; the fake provider's market; fake
engines for the machines it hands out. Nothing here spends money.
"""

import time

import httpx
import pytest
from fakes.harness import APP_KEY, EngineSpec, ServerHandle, pool_harness
from gpm_server.providers import default_offer as market_offer
from gpm_server.supervisor.control import create_control_app


def default_offer(*args, **overrides):
    """Downloads free here: these tests are about placing models, not about what a download
    costs (D131)."""
    overrides.setdefault("download_per_gb", 0.0)
    return market_offer(*args, **overrides)


ADMIN = "gpmx_multi_admin"
SHARED, CHAT, EMBED, THIRD = "m1", "chat", "embed", "third"
CATALOG = {
    CHAT: {"variants": [{"tag": CHAT, "size_gb": 4}], "workloads_only": True},
    EMBED: {"variants": [{"tag": EMBED, "size_gb": 1}], "workloads_only": True},
    THIRD: {"variants": [{"tag": THIRD, "size_gb": 1}], "workloads_only": True},
}


@pytest.fixture
def pool():
    with pool_harness(
        [EngineSpec(id="laptop", resident={SHARED}, workers=4)],
        model_set=[SHARED], catalog=CATALOG,
        rentable=[EngineSpec(id=f"market-{i}", resident={CHAT, EMBED, THIRD}, workers=4) for i in range(4)],
        rented={
            "provider": "fake", "workers": 2,
            "offer_policy": {"min_disk_gb": 10, "max_all_in_hourly": 1.0},
            "bidding": {"premium": 0.02}, "scale": {"scale_up_after_s": 0},
            "teardown": {"idle_minutes": 30},
        },
        extra_config={
            "auth": {"app_keys": [APP_KEY], "admin_keys": [ADMIN]},
            "limits": {"max_rented_hosts": 4},
            "workloads": {"min_reliability": 0.0, "borrow_share": 0.5},
        },
    ) as harness:
        harness.supervisor.fleet.provider.offers = [
            default_offer(f"o-{i}", f"m-{i}", min_bid_hourly=0.20) for i in range(4)
        ]
        control = ServerHandle(create_control_app(harness.supervisor, harness.config), harness.loop)
        harness.control_url = control.base_url
        try:
            yield harness
        finally:
            control.stop()


def admin(pool):
    return httpx.Client(base_url=pool.control_url, headers={"Authorization": f"Bearer {ADMIN}"}, timeout=30)


def until(pool, check, what, within=20.0):
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        pool.reprobe()
        if check():
            return
        time.sleep(0.05)
    raise AssertionError(f"not {what} within {within}s")


def request(*models):
    models = models or ((CHAT, 30, 2), (EMBED, 5, 2))
    return {"name": "research", "hours": 2, "max_spend": 5.0,
            "models": [{"model": m, "latency_s": latency, "parallel": parallel} for m, latency, parallel in models]}


def create(pool, body):
    with admin(pool) as control:
        made = control.post("/pool/workloads", json=body)
    assert made.status_code == 201, made.text
    pool.loop.run(pool.state.registry.refresh())
    return made.json()


def ask(pool, key, model):
    with pool.client(key=key) as app:
        return app.post("/v1/chat/completions", json={"model": model, "messages": [{"role": "user", "content": "hi"}]})


def test_a_workload_of_two_models_plans_one_group_per_model(pool):
    """A machine holds one model, so a workload of two plans a group of hosts for each, and the
    plan offers no other placement to choose."""
    with admin(pool) as control:
        plan = control.post("/pool/workloads/plan", json=request()).json()["plan"]
    assert plan["refused"] is None, plan
    assert [g["models"] for g in plan["groups"]] == [[CHAT], [EMBED]]
    assert "placement" not in plan and "placements" not in plan
    assert all("caps" not in g for g in plan["groups"])
    assert plan_of(pool, (CHAT, 30, 1), (EMBED, 5, 1), (THIRD, 5, 1))["hosts_at_start"] == 3


def test_a_workload_asking_for_a_placement_is_refused_in_words(pool):
    """Placing several models on one machine is gone: a request that still asks for it is told
    so, rather than having the word silently ignored."""
    for placement in ("together", "apart", "auto"):
        with admin(pool) as control:
            answer = control.post("/pool/workloads", json={**request(), "placement": placement})
        assert answer.status_code == 400, answer.text
        assert "a machine holds one model" in answer.json()["detail"]
        assert "placement is not asked for" in answer.json()["detail"]
    assert pool.supervisor.workloads.store.all() == []


def test_each_model_gets_hosts_of_its_own_and_serves_once_each_has_one(pool):
    key = create(pool, request())["connection"]["api_key"]
    workload = pool.supervisor.workloads.get("research")
    assert {g.models for g in workload.groups} == {(CHAT,), (EMBED,)}
    until(pool, lambda: len([h for h in pool.supervisor.fleet.hosts_of("research") if h.state == "ready"]) == 2,
          "a host for each model")
    held = sorted(tuple(h.models) for h in pool.supervisor.fleet.hosts_of("research"))
    assert held == [(CHAT,), (EMBED,)], "each host holds its own group's model and nothing else"
    until(pool, lambda: pool.supervisor.workloads.get("research").state == "serving", "serving")
    pool.loop.run(pool.state.registry.refresh())
    served_on = {}
    for model in (CHAT, EMBED):
        answer = ask(pool, key, model)
        assert answer.status_code == 200, answer.text
        served_on[model] = answer.headers["X-GPM-Host"]
    by_host = {h.host_id: h.models for h in pool.supervisor.fleet.hosts_of("research")}
    assert by_host[served_on[CHAT]] == (CHAT,) and by_host[served_on[EMBED]] == (EMBED,)


def test_two_groups_short_of_their_start_never_hold_each_other_back(pool):
    """Found in review: each group yielded to the other's shortfall, and with one slot left
    neither rented. Groups yield in their order, as workloads do: the first takes the slot."""
    pool.supervisor.config.limits.max_rented_hosts = 1
    body = request((CHAT, 30, 2), (EMBED, 5, 2))
    workloads = pool.supervisor.workloads
    plan = pool.loop.run(workloads.plan(__import__("gpm_server.supervisor.workloads", fromlist=["x"]).WorkloadRequest.of(
        "research", [__import__("gpm_server.workload_store", fromlist=["x"]).ModelTarget(m["model"], m["latency_s"], m["parallel"])
                     for m in body["models"]], 2, max_spend=5.0)))
    assert plan["refused"], "two hosts to start, and room for one: refused at the plan"
    # Room made after creation shrinks: the first group still rents into what is left.
    pool.supervisor.config.limits.max_rented_hosts = 4
    create(pool, body)
    pool.supervisor.config.limits.max_rented_hosts = 1
    fleet = pool.supervisor.fleet
    fleet.workloads = {w.name: w for w in workloads.store.active()}  # as a pass would read them
    first, second = [g.key for g in workloads.get("research").groups]
    assert fleet.reserved_hosts(besides="research", group=first) == 0, "the first group yields to no sibling"
    assert fleet.reserved_hosts(besides="research", group=second) == 1, "the second yields to the first's shortfall"
    pool.reprobe()
    assert len(fleet.hosts_of("research", first)) == 1 and not fleet.hosts_of("research", second)


@pytest.mark.parametrize("body, words", [
    ({"models": [{"model": CHAT, "latency_s": 5, "parallel": 1}] * 2}, "each model is named once"),
    ({"models": [{"model": CHAT, "latency_s": 5, "parallel": 1}], "model": CHAT}, "not both"),
    ({"models": [{"model": CHAT, "latency_s": 5, "parallel": -1}]}, "parallel must be a number above zero"),
    ({"models": [{"model": CHAT, "latency_s": 5, "parallel": 0}]}, "so it has no max_spend"),
    ({"models": [{"model": CHAT, "latency_s": 5, "parallel": 7.9}]}, "must be a whole number"),
    ({"models": [{"model": CHAT, "latency_s": 5, "parallel": 10**9}]}, "at most 100000"),
    ({"models": [{"model": CHAT, "latency_s": -1, "parallel": 1}]}, "above zero"),
    ({"models": [], }, "models is a list"),
    ({"placement": "apart"}, "placement is not asked for"),
])
def test_what_a_workload_of_several_models_may_not_be_is_said(pool, body, words):
    with admin(pool) as control:
        answer = control.post("/pool/workloads/plan", json={**request(), **body})
    assert answer.status_code == 400 and words in answer.json()["detail"], answer.text


def test_more_models_than_the_pool_allows_is_refused(pool):
    pool.supervisor.config.workloads.max_models = 2
    with admin(pool) as control:
        answer = control.post("/pool/workloads/plan", json=request((CHAT, 30, 1), (EMBED, 5, 1), (THIRD, 5, 1)))
    assert answer.status_code == 400 and "at most 2 models" in answer.json()["detail"]


def test_the_command_line_plans_several_models(pool, capsys, monkeypatch):
    import test_workloads_end_to_end
    from test_workloads_end_to_end import cli

    monkeypatch.setattr(test_workloads_end_to_end, "ADMIN", ADMIN)
    code, out, err = cli(pool, capsys, monkeypatch, "workload", "plan", "research",
                         "--model", CHAT, "--latency", "30", "--parallel", "2",
                         "--model", EMBED, "--latency", "5", "--parallel", "2", "--hours", "2", "--max-spend", "5")
    assert code == 0, err
    assert "chat (chat): 2 at once, 30s p95" in out and "  chat: 1 host(s)" in out and "  embed: 1 host(s)" in out
    assert pool.supervisor.workloads.store.all() == []
    code, _, err = cli(pool, capsys, monkeypatch, "workload", "plan", "research",
                       "--model", CHAT, "--latency", "30", "--model", EMBED, "--hours", "2")
    assert code == 2 and "repeat the three" in err


def test_an_infinite_number_is_refused_in_words_not_a_500(pool):
    """Python's JSON reads 1e400 as infinity; `int()` of it raised past the handler."""
    with admin(pool) as control:
        answer = control.post("/pool/workloads/plan", headers={"content-type": "application/json"},
                              content='{"name": "research", "hours": 2, "model": "chat", "latency_s": 5, "parallel": 1e400}')
    assert answer.status_code == 400 and "above zero" in answer.json()["detail"]


# --- found in review ---


def targets(*models):
    from gpm_server.workload_store import ModelTarget

    return [ModelTarget(m, latency, parallel) for m, latency, parallel in models]


def plan_of(pool, *models, max_spend=5.0):
    from gpm_server.supervisor.workloads import WorkloadRequest

    return pool.loop.run(pool.supervisor.workloads.plan(
        WorkloadRequest.of("research", targets(*models), 2, max_spend=max_spend)))


def test_each_model_is_judged_against_its_own_target(pool):
    """Found in review: one mixed p95 against the tightest target read a slow chat as a miss for
    both, and a busy model crowded the other out of the window."""
    import time as clock

    create(pool, request())
    rows = [(CHAT, 14_000)] * 30 + [(EMBED, 400)] * 2100
    for i, (model, ms) in enumerate(rows):
        pool.database.execute(
            "INSERT INTO request_log (ts, request_id, outcome, model_requested, latency_ms, workload) "
            "VALUES (?, ?, 'ok', ?, ?, 'research')", (clock.time(), f"r{i}", model, ms))
    view = pool.supervisor.workloads.view(pool.supervisor.workloads.get("research"))
    answers = view["answers"]
    assert answers["by_model"][CHAT]["count"] == 30 and answers["by_model"][CHAT]["meets_target"]
    assert answers["by_model"][EMBED]["meets_target"] and answers["meets_target"] is True


def test_a_workload_host_is_shown_holding_its_own_models_not_the_shared_set(pool):
    """Found live: a workload's host serving gemma4:26b and e4b was shown on its
    page as still to download the shared pool's gemma4:31b — the host page read the shared
    rented set, not what the host was bought for. The host itself was prepared correctly."""
    create(pool, request())
    fleet = pool.supervisor.fleet
    until(pool, lambda: any(h.state == "ready" for h in fleet.hosts_of("research")), "a host ready")
    host = next(h for h in fleet.hosts_of("research") if h.state == "ready")
    with admin(pool) as control:
        detail = control.get(f"/pool/hosts/{host.host_id}").json()
        status = control.get("/pool/status").json()
    assert set(detail["required_tags"]) == set(host.models) and len(host.models) == 1, detail["required_tags"]
    assert SHARED not in detail["required_tags"]
    row = next(r for r in status["rented"] if r["host_id"] == host.host_id)
    assert set(row["served"]) == set(host.models), row["served"]


def test_a_two_model_plan_still_sees_the_cards_that_hold_one_model(pool):
    """D123: the plan's one search asks the provider to filter, and must ask for what one
    model needs — a search sized for both models on one card would hide the cards that hold
    one, and the workload could never be priced."""
    from gpm_server.providers import default_offer

    fleet = pool.supervisor.fleet
    alone = max(fleet.policy_for((m,), {m: m}).min_gpu_memory_gb for m in (CHAT, EMBED))
    fleet.provider.offers = [default_offer(f"one-{i}", f"m-one-{i}", min_bid_hourly=0.20, gpu_memory_gb=alone)
                             for i in range(4)]
    with admin(pool) as control:
        plan = control.post("/pool/workloads/plan", json=request()).json()["plan"]
    assert plan["refused"] is None, plan
    assert [g["models"] for g in plan["groups"]] == [[CHAT], [EMBED]]


def test_a_workload_never_rents_a_host_its_budget_cannot_carry(pool):
    """D124. Found live: a $5, 1.75-hour workload fell back to a $7.17/h on-demand host, which
    would have spent its budget in forty minutes. A host the budget cannot pay for over the
    hours left is refused; a cheaper one is taken, or nothing, said in words."""
    from gpm_server.providers import default_offer

    fleet = pool.supervisor.fleet
    pool.supervisor.config.rented.offer_policy.max_all_in_hourly = 10.0
    # Planned on cheap machines, as it was live; by the time it rents, only a dear one is left.
    create(pool, {**request(), "max_spend": 5.0})
    fleet.provider.offers = [default_offer("dear", "m-dear", min_bid_hourly=7.00, on_demand_hourly=7.20,
                                           all_in_hourly=7.20, interruptible=False)]
    for _ in range(3):
        pool.reprobe()
    assert fleet.hosts_of("research") == [], "a host the budget cannot carry is never rented"
    refused = [e for e in pool.supervisor.events.recent(100) if e["kind"] == "rent_refused"]
    assert any("more than the $" in e["summary"] and "budget has left" in e["summary"] for e in refused)


def test_a_workload_its_budget_cannot_grow_stops_searching_until_something_changes(pool):
    """D126. Found live: a workload two hosts short of nothing, its budget carrying no third,
    searched ten times a minute — every search spending the provider's daily quota."""
    from gpm_server.providers import default_offer

    fleet = pool.supervisor.fleet
    pool.supervisor.config.rented.offer_policy.max_all_in_hourly = 10.0
    create(pool, {**request(), "max_spend": 5.0})
    fleet.provider.offers = [default_offer("dear", "m-dear", min_bid_hourly=7.00, on_demand_hourly=7.20,
                                           all_in_hourly=7.20, interruptible=False)]
    pool.reprobe()
    assert any(e["kind"] == "workload_budget_bound" for e in pool.supervisor.events.recent(100))
    searched = fleet.provider.calls.count("search_offers")
    for _ in range(3):
        pool.reprobe()
    assert fleet.provider.calls.count("search_offers") == searched, "nothing changed: no search"
    # More dollars: the budget may carry a host now, so the market is asked again.
    pool.supervisor.workloads.extend("research", max_spend=50.0, confirm=True)
    pool.reprobe()
    assert fleet.provider.calls.count("search_offers") > searched
    assert len(fleet.hosts_of("research")) >= 1