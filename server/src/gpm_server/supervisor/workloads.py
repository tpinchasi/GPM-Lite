"""Workloads, from the supervisor's side (docs/spec/workloads.md, D115).

Creating one works out what it needs — the build, how many answers a host may serve and still
meet the latency target, how many hosts it starts with, which kind of rental, what it would
cost — and opens nothing until the budget is known: typed, or derived and sent back to confirm.
Then one lease bound to the workload, one row, and one key shown once.

Each pass moves every workload along: `preparing` until one of its own hosts is ready, then
`serving`; `ending` once its lease is no longer open, for whatever reason (its caps, its time,
an operator); `ended` once its last host is gone. A workload's key is refused from `ending` on.
"""

from __future__ import annotations

import asyncio
import dataclasses
import math
import time
import uuid
from typing import TYPE_CHECKING, Any, Optional, Sequence

from .. import run_limits
from .. import workloads as math_
from ..catalog import workload_build
from ..config import best_models_named
from ..ledger import LeaseRefused
from ..strategies import rank_offers
from ..workload_store import Group, ModelTarget, Workload, WorkloadStore
from .renting import Found, not_asked_of, not_asked_unnamed

if TYPE_CHECKING:
    from .service import Supervisor


class WorkloadRefused(Exception):
    """A workload that cannot be created, extended or ended as asked — said in words."""


def kind_matches(kind: str, interruptible: bool) -> bool:
    """Whether a rented machine is of a workload's kind (`machines=`): `roi` takes either."""
    return kind == "roi" or (kind == "interruptible") == interruptible


def parse_policy(body: dict) -> dict[str, Any]:
    """The spending policy a create or a change carries (D165), checked — `{}` where it carries
    none: `bursts.hosted` (paid from the pool's hosted budget, never one of its own) and
    `bursts.rented`. A workload's steady capacity is its `parallel` at
    its `latency_s`, as it always was, so `steady` is refused in words rather than accepted and
    ignored."""
    from pydantic import ValidationError

    from ..config import RentedBurst, WorkloadHostedBurst

    if "steady" in body:
        raise WorkloadRefused("a workload's steady capacity is its parallel at its latency_s: send those, and "
                              "the pool works out the hosts that meet them")
    if "serve" in body:
        raise WorkloadRefused("serve is not a field here: a workload's spending policy is its bursts")
    bursts = body.get("bursts")
    if bursts is None:
        return {}
    if not isinstance(bursts, dict):
        raise WorkloadRefused("bursts is an object: {\"hosted\": {...}, \"rented\": {...}}")
    unknown = sorted(set(bursts) - {"hosted", "rented"})
    if unknown:
        raise WorkloadRefused(f"bursts are hosted and rented, not {unknown}")
    policy: dict[str, Any] = {}
    for name, model in (("hosted", WorkloadHostedBurst), ("rented", RentedBurst)):
        raw = bursts.get(name)
        if raw is None:
            continue
        try:
            burst = model.model_validate(raw)
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(part) for part in first.get("loc", ()))
            message = str(first.get("msg")).removeprefix("Value error, ")
            raise WorkloadRefused(f"bursts.{name}{'.' + where if where else ''}: {message}") from None
        policy[name] = burst.model_dump(exclude_none=True)
    return policy


def describe_policy(policy: dict[str, Any]) -> str:
    """A policy in words, for the event log."""
    said = []
    hosted, rented = policy.get("hosted"), policy.get("rented")
    if hosted:
        said.append(f"hosted APIs after {hosted['after_s']:g}s, within the pool's hosted budget")
    if rented:
        said.append(f"up to {rented['max_hosts']} more host(s) once a burst has lasted {rented['after_min']:g} min, "
                    f"within {rented['budget']}")
    return "; ".join(said) or "no bursts"


@dataclasses.dataclass(frozen=True)
class WorkloadRequest:
    name: str
    model: str
    latency_s: float
    parallel: int
    hours: float
    max_spend: Optional[float] = None
    profile: Optional[str] = None
    kind: str = "roi"
    #: Several models, each with its own target (D118); empty for one: `model`, `latency_s`
    #: and `parallel` above. With several, those three are the first model's.
    targets: tuple[ModelTarget, ...] = ()
    #: Its spending policy (D165), as `parse_policy` returns it: a rented burst is paid from the
    #: same lease, so the budget a plan derives carries it.
    policy: Optional[dict] = None

    @classmethod
    def of(cls, name: str, targets: Sequence[ModelTarget], hours: float, **rest: Any) -> "WorkloadRequest":
        targets = tuple(targets)
        if not targets:
            raise WorkloadRefused("a workload names at least one model")
        first = targets[0]
        # One model's target is kept whole too: it may carry its own run limit (D314).
        return cls(name=name, model=first.model, latency_s=first.latency_s, parallel=first.parallel, hours=hours,
                   targets=targets, **rest)

    @property
    def all_targets(self) -> tuple[ModelTarget, ...]:
        return self.targets or (ModelTarget(self.model, self.latency_s, self.parallel),)

    @property
    def models(self) -> tuple[str, ...]:
        return tuple(t.model for t in self.all_targets)

    @property
    def total_parallel(self) -> int:
        return sum(t.parallel for t in self.all_targets)

    @property
    def on_machines(self) -> tuple[ModelTarget, ...]:
        """Its models that run on machines rented for it; the rest are served by hosted APIs
        alone (D165)."""
        return tuple(t for t in self.all_targets if t.on_machines)

    @property
    def hosted_alone(self) -> tuple[str, ...]:
        return tuple(t.model for t in self.all_targets if not t.on_machines)


KINDS = ("roi", "on_demand", "interruptible")
#: The most answers at once one model may ask for: far past any pool's hosts, and a bound on the
#: work sizing it takes.
MAX_PARALLEL = 100_000


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise WorkloadRefused(f"{name} must be a number above zero")
    return float(value)


def _whole(value: Any, name: str) -> int:
    number = _finite(value, name)
    if number != int(number):
        raise WorkloadRefused(f"{name} must be a whole number")
    if number > MAX_PARALLEL:
        raise WorkloadRefused(f"{name} is at most {MAX_PARALLEL}")
    return int(number)


def parse_targets(body: dict) -> list[ModelTarget]:
    """A request's models, from untrusted JSON (D118): one model — `model`, `latency_s`, `parallel`
    and optionally `max_run_s` — or several as `models: [{model, latency_s, parallel, max_run_s},
    ...]`, each on hosts of its own. Every number is refused in words, never truncated. Shared by
    the control API and by programs. `max_run_s` (D314) is seconds or `unlimited`; unset is no limit."""
    if body.get("placement") is not None:
        raise WorkloadRefused("a machine holds one model, so a workload of several models rents hosts for each "
                              "model apart: placement is not asked for — leave it out")
    if body.get("models") is not None:
        if body.get("model") is not None:
            raise WorkloadRefused("send model, or models — not both")
        if body.get("max_run_s") is not None:
            raise WorkloadRefused("with models, give each model its own max_run_s inside its entry")
        listed = body["models"]
        if not isinstance(listed, list) or not listed or not all(isinstance(m, dict) for m in listed):
            raise WorkloadRefused("models is a list of {model, latency_s, parallel}")
    else:
        listed = [body]
    targets = []
    for entry in listed:
        model = entry.get("model")
        if not isinstance(model, str) or not model.strip():
            raise WorkloadRefused("each model is named: model is required")
        if entry.get("parallel") is None:
            raise WorkloadRefused(f"{model}: parallel is required — 0 for a model served by hosted APIs alone")
        try:
            # How long one run of it may take (D314): `unlimited` and unset are the same — no limit.
            max_run_s = run_limits.seconds(run_limits.parse(entry.get("max_run_s"), f"{model}: max_run_s"))
        except ValueError as bad:
            raise WorkloadRefused(str(bad)) from None
        if entry["parallel"] == 0 and not isinstance(entry["parallel"], bool):
            # Served by hosted APIs alone (D165): no machine, so no latency a machine is sized for.
            latency = entry.get("latency_s")
            if latency not in (None, 0):
                _finite(latency, f"{model}: latency_s")
            targets.append(ModelTarget(model.strip(), float(latency or 0.0), 0, max_run_s))
            continue
        if entry.get("latency_s") is None:
            raise WorkloadRefused(f"{model}: latency_s is required where parallel is above 0")
        targets.append(ModelTarget(model.strip(), _finite(entry["latency_s"], f"{model}: latency_s"),
                                   _whole(entry["parallel"], f"{model}: parallel"), max_run_s))
    return targets


class Workloads:
    def __init__(self, supervisor: "Supervisor"):
        self.supervisor = supervisor
        self.store = WorkloadStore(supervisor.db)
        #: One creation at a time: a plan awaits the market, and two creations in flight would
        #: both pass the caps and the name check that the other was about to fill.
        self._creating = asyncio.Lock()

    @property
    def config(self) -> Any:
        return self.supervisor.config

    @property
    def fleet(self) -> Any:
        return self.supervisor.fleet

    # --- what a workload would be ---

    def _build(self, req: WorkloadRequest) -> tuple[dict[str, str], int]:
        """The build each model's hosts fetch, and how many cards each copy spans: a profile's,
        where one is named, otherwise the catalog's first build rented machines can run (D98's
        rule)."""
        rented = self.config.rented
        for model in req.models:
            entry = self.config.catalog.get(model)
            if model not in self.config.pool.model_set and not (entry and entry.workloads_only):
                raise WorkloadRefused(
                    f"{model!r} is neither in the pool's model set nor a workloads-only model in its catalog; "
                    "add it — as workloads-only, and the shared hosts never fetch it"
                )
        if req.profile:
            models = rented.model_profiles.get(req.profile)
            if models is None:
                # Only the profiles holding a model it names: a program learns nothing of the rest.
                holding = [n for n, held in rented.model_profiles.items() if any(m in held for m in req.models)]
                raise WorkloadRefused(f"no model profile {req.profile!r}; "
                                      + ((f"profiles holding {req.models[0]}" if len(req.models) == 1 else
                                          f"profiles holding any of {', '.join(req.models)}")
                                         + f": {', '.join(holding)}"
                                         if holding else f"none holds {', '.join(req.models)}"))
            missing = [m for m in req.models if m not in models]
            if missing:
                raise WorkloadRefused(f"profile {req.profile!r} does not hold {', '.join(repr(m) for m in missing)}")
            return {m: models[m] for m in req.models}, rented.cards_per_copy(req.profile)
        builds = {}
        for model in req.models:
            # Only a build the rented engine serves (D142), from an image that carries what it
            # needs (D146) — else the workload would rent hosts that could never answer it.
            chosen = workload_build(self.config, model)
            if chosen is None:
                raise WorkloadRefused(
                    f"{model!r} has no build rented hosts can serve ({self.config.rented_engine()}, from the images "
                    f"listed); {self._profile_hint(model, req.models)}"
                )
            builds[model] = chosen.tag
        return builds, 1

    def _profile_hint(self, model: str, models: Sequence[str]) -> str:
        """What to do about a model `rented.engine` has no build of (D211): name a profile that
        holds it — one holding every model of the workload, since a workload names one — or, with
        none, add a build to the catalog."""
        rented = self.config.rented
        profiles = rented.model_profiles if rented is not None else {}
        holding = [name for name, held in profiles.items() if model in held]
        if not holding:
            return "add one to the catalog, or a model profile that holds it"
        every = [name for name in holding if all(m in profiles[name] for m in models)]
        if every:
            return f"name a profile that holds it: {', '.join(every)}"
        return (f"{'profile' if len(holding) == 1 else 'profiles'} {', '.join(holding)} "
                f"{'holds' if len(holding) == 1 else 'hold'} it, but none holds every model of this workload, "
                "and a workload names one profile")

    def _check_request(self, req: WorkloadRequest) -> None:
        if req.on_machines and (self.fleet is None or self.config.rented is None):
            raise WorkloadRefused("this pool has no rented capacity: a workload rents its own hosts — "
                                  "parallel 0 serves a model by hosted APIs alone")
        if not math_.valid_name(req.name):
            raise WorkloadRefused("a workload's name is lower-case letters, digits and '-', up to 40, starting with a letter or digit")
        existing = self.store.get(req.name)
        if existing is not None:
            raise WorkloadRefused(
                f"workload {req.name!r} already exists ({existing.state}); names are never reused, so logs stay unambiguous"
            )
        if req.kind not in KINDS:
            raise WorkloadRefused(f"kind is one of {', '.join(KINDS)}")
        targets = req.all_targets
        most = self.config.workloads.max_models
        if len(targets) > most:
            raise WorkloadRefused(f"a workload serves at most {most} models, not {len(targets)}")
        if len({t.model for t in targets}) != len(targets):
            raise WorkloadRefused("each model is named once")
        # The operator's best models for this workload (D350) are among its own: a best model
        # its key could not ask for would be advice no request could follow.
        # Every model of a list (D362): the one the key would be told to use is any of them.
        for kind, _start, language, model in best_models_named(self.config.workloads.best.get(req.name, {})):
            if model not in {t.model for t in targets}:
                where = "" if language == "default" else f" in {language}"
                raise WorkloadRefused(
                    f"workloads.best.{req.name} names {model!r} as its best model for {kind}{where}, and "
                    f"workload {req.name!r} would not serve it: add it to the workload's models, or change "
                    "that entry in the pool's file")
        for t in targets:
            if not isinstance(t.parallel, int) or isinstance(t.parallel, bool) or t.parallel < 0:
                raise WorkloadRefused(f"{t.model}: parallel is how many answers at once on machines: 0 or more")
            if t.parallel > MAX_PARALLEL:
                raise WorkloadRefused(f"{t.model}: parallel is at most {MAX_PARALLEL}")
            if t.parallel and self.config.hosted_only(t.model):
                raise WorkloadRefused(
                    f"{t.model!r} has no build a machine runs: it is served by hosted APIs alone — send parallel 0, "
                    "with a hosted burst")
            if t.parallel and not (isinstance(t.latency_s, (int, float)) and math.isfinite(t.latency_s)
                                   and t.latency_s > 0):
                raise WorkloadRefused(f"{t.model}: the latency target must be above zero seconds")
        if not (math.isfinite(req.hours) and req.hours > 0):
            raise WorkloadRefused("hours must be above zero")
        if req.max_spend is not None and not (math.isfinite(req.max_spend) and req.max_spend > 0):
            raise WorkloadRefused("a dollar cap must be above zero")
        if not req.on_machines and req.max_spend is not None:
            raise WorkloadRefused("it rents no machine — every model is served by hosted APIs alone — so it has no "
                                  "max_spend: what it spends is held against the pool's hosted budget")

    def _reserved_hosts(self) -> int:
        """Hosts other workloads still mean to rent: their start, less what they have — per group
        (D118). Counted against the pool's host limit, so two workloads created back to back
        cannot both pass and the second starve (the review's finding 8)."""
        reserved = 0
        for workload in self.store.active():
            if workload.state not in ("preparing", "serving"):
                continue
            for group in workload.groups:
                have = len(self.fleet.hosts_of(workload.name, group.key))
                reserved += max(0, group.hosts_at_start - have)
        return reserved

    async def plan(self, req: WorkloadRequest) -> dict[str, Any]:
        """Everything creating it would do, and nothing else: nothing is opened or rented."""
        return await self._plan(req)

    async def _plan(self, req: WorkloadRequest) -> dict[str, Any]:
        """Everything creating it would do, and nothing else: nothing is opened or rented.

        With several models, each is a group of hosts of its own (D118), all priced from one
        market search. Its models served by hosted APIs alone (D165) take no part in that: they
        have no hosts."""
        self._check_request(req)
        # What creating it would refuse, the plan says: a policy its models cannot be served under.
        self.check_policy(req.all_targets, req.policy or {})
        if not req.on_machines:
            return self._plan_without_machines(req)
        if req.hosted_alone:
            machines = WorkloadRequest.of(
                req.name, req.on_machines, req.hours, max_spend=req.max_spend, profile=req.profile, kind=req.kind,
                policy=req.policy)
            plan = await self._plan_machines(machines)
            plan["models"] = [t.as_dict() for t in req.all_targets]
            plan["hosted_alone"] = list(req.hosted_alone)
            plan["reasons"].append(f"served by hosted APIs alone, no machine: {', '.join(req.hosted_alone)}")
            return plan
        return await self._plan_machines(req)

    def _plan_without_machines(self, req: WorkloadRequest) -> dict[str, Any]:
        """A workload whose every model is served by hosted APIs alone (D165): nothing to search
        for, size or rent, paid from the pool's hosted budget, and serving from the start."""
        first = req.all_targets[0]
        open_now = [w for w in self.store.active() if w.state in ("preparing", "serving")]
        most = self.config.workloads.max_open
        return {
            "name": req.name, "model": first.model, "build": None, "cards_per_copy": 1,
            "latency_s": first.latency_s, "parallel": 0, "hours": req.hours, "kind": req.kind,
            "models": [t.as_dict() for t in req.all_targets], "builds": {}, "groups": [],
            "hosted_alone": list(req.hosted_alone), "offers_seen": 0, "offers_passed": 0,
            "workers_per_host": 0, "workers_measured": False, "sizing": [], "hosts_at_start": 0,
            "first_host": None, "minutes_to_serve": 0, "max_spend": 0.0, "budget_derived": False,
            "derived_budget": 0.0, "hourly_total": 0.0, "borrow_while_starting": False, "borrow_by_model": {},
            "reasons": ["served by hosted APIs alone: nothing is rented, and it serves from the start, "
                        "paid from the pool's hosted budget"],
            "refused": (f"{len(open_now)} workloads are running, at the pool's limit of {most}"
                        if len(open_now) >= most else None),
        }

    async def _plan_machines(self, req: WorkloadRequest) -> dict[str, Any]:
        self._check_request(req)
        targets = req.all_targets
        builds, cards = self._build(req)
        now = time.time()
        sketch = Workload(
            name=req.name, model=targets[0].model, builds=builds, latency_s=targets[0].latency_s,
            parallel=req.total_parallel, kind=req.kind, lease_id="", state="preparing", workers_per_host=0,
            hosts_at_start=0, plan={"cards_per_copy": cards}, created_at=now, updated_at=now, targets=targets,
        )
        fleet = self.fleet
        models = req.models
        kinds = {"on_demand": "on_demand", "interruptible": "interruptible"}.get(req.kind, "both")
        # One search for every group: the market is asked broadly and filtered here, so each
        # group re-prices and ranks the same offers for its own disk and card (the review's finding 7).
        # The loosest needs of any group: the provider is asked to filter (D123).
        candidates = [(m,) for m in models]
        # A workload naming a profile has its image chosen as that profile's machine has (D366):
        # the plan and the rental ask the same questions.
        profile = req.profile
        needs = [fleet.workload_policy(g, {m: builds[m] for m in g}, cards, profile) for g in candidates]
        # The cards' platform likewise (D303): every platform any group is searched for, so the
        # provider leaves out no card a group would take — and each group's own is checked again
        # where it is priced.
        platforms = list(dict.fromkeys(a for p in needs for a in (p.accelerators or [])))
        # The CUDA a machine is placed at (D339) likewise: the least any group's is, and
        # none where a group's is none — a group on AMD's cards, or one whose image needs no driver.
        placed = [p.placement_cuda_version for p in needs]
        search = needs[0].model_copy(update={
            "min_gpu_memory_gb": min(p.min_gpu_memory_gb for p in needs),
            "min_disk_gb": min(p.min_disk_gb for p in needs),
            "accelerators": platforms,
        }).placed_at_cuda(None if None in placed else min(placed, key=lambda v: tuple(int(n) for n in v.split("."))))
        # The market is not asked where no platform is left to search for, for any group (D303): no
        # offer could pass — as its rental would not ask one — and the plan says why.
        cannot = (
            None if platforms else fleet.no_platform_refusal(models, dict(builds), cards_per_copy=cards)) or (
            # Nor one whose every image is known not to load a build's architecture (D366).
            fleet.architecture_refusal(models, dict(builds), profile, fleet.workload_platform(models, builds, cards)))
        found = await fleet._offers(search, kinds) if cannot is None else []
        # What this search alone did (D317): read off its answer, never the fleet's last search,
        # which a search run meanwhile replaces — and which may say where the pool rents.
        searched = {"not_asked": not_asked_unnamed(not_asked_of(found)),
                    "error": found.error if isinstance(found, Found) else fleet.last_offer_error}
        # Priced only on what it could rent: a provider with no dead-man timer serves no lease
        # longer than it may run, so its offers would quote a price the workload never pays (D129).
        short = [o for o in found if (fleet.lease_hours_on(o.connection) or float("inf")) < req.hours]
        offers = [o for o in found if o not in short]
        plan: dict[str, Any] = {
            "name": req.name, "model": targets[0].model, "build": builds[targets[0].model], "cards_per_copy": cards,
            "latency_s": targets[0].latency_s, "parallel": req.total_parallel, "hours": req.hours, "kind": req.kind,
            "models": [t.as_dict() for t in targets], "builds": builds,
            # Kept with the workload: its machines start from this profile's image, with its options (D366).
            "profile": profile,
            "offers_seen": len(offers), "refused": None, "reasons": [],
        }
        if cannot is not None:
            plan["refused"], plan["offers_passed"] = cannot, 0
            return plan
        if short and not offers:
            limit = min(fleet.lease_hours_on(o.connection) for o in short)
            # Said to applications too: how long, never where the pool rents.
            plan["refused"] = (f"a workload here runs at most {limit:g}h, not {req.hours:g}h: where it would rent, "
                               "no dead-man timer could stop a host billing")
            plan["offers_passed"] = 0
            return plan
        option = self._price(req, sketch, [(m,) for m in models], offers, builds, cards, searched)
        if option.get("refused") is not None:
            plan["refused"] = option["refused"]
            plan["offers_passed"] = option.get("offers_passed", 0)
            if option.get("rejected_by_reason"):
                plan["rejected_by_reason"] = option["rejected_by_reason"]
            return plan
        burst = self._rented_burst(req)
        option["derived"] = math_.derived_budget(1, req.hours, option["hourly"])
        if burst is not None:
            # A rented burst is paid from the same lease (D165): the most its hosts could cost over
            # the hours — each group's at its first host's price, the whole time — or its budget
            # over every day and month the hours touch, if less.
            most_hourly = sum(burst.max_hosts * g["first_host"]["hourly"] for g in option["groups"])
            option["burst_money"] = min(math_.derived_budget(1, req.hours, most_hourly),
                                        math.ceil(burst.budget.most_over(now, req.hours) * 100) / 100)
            option["derived"] = round(option["derived"] + option["burst_money"], 2)
        budget_here = req.max_spend if req.max_spend is not None else option["derived"]
        option["cap_refused"] = self._cap_refusal(option["hosts"], option["hourly"] / max(1, option["hosts"]),
                                                  budget_here, req.hours)
        groups = option["groups"]
        first = groups[0]
        hosts = option["hosts"]
        derived = option["derived"]
        budget = req.max_spend if req.max_spend is not None else derived
        plan["reasons"] += [r for g in groups for r in g["kind_reasons"]]
        plan.update({
            "groups": [{k: g[k] for k in ("models", "builds", "hosts_at_start", "workers_per_host",
                                          "cards_per_copy", "first_host", "sizing", "latency_curves",
                                          "minutes_to_serve", "hourly_total")} for g in groups],
            "offers_passed": option["offers_passed"],
            "workers_per_host": first["workers_per_host"],
            "workers_measured": all(g["measured"] for g in groups),
            "sizing": [s for g in groups for s in g["sizing"]],
            "latency_curve": first["latency_curves"].get(targets[0].model, {}),
            "hosts_at_start": hosts,
            "first_host": first["first_host"],
            "minutes_to_serve": max(g["minutes_to_serve"] for g in groups),
            "max_spend": round(budget, 2),
            "budget_derived": req.max_spend is None,
            "derived_budget": derived,
        })
        if burst is not None:
            plan["rented_burst"] = {**burst.model_dump(exclude_none=True), "in_the_budget": option["burst_money"]}
            plan["reasons"].append(
                f"a rented burst: up to {burst.max_hosts} more host(s) per group once a burst has lasted "
                f"{burst.after_min:g} min, within {burst.budget.model_dump(exclude_none=True)}; "
                f"${option['burst_money']:.2f} of it is in the derived budget, paid from the same lease")
        burn_now = sum(h.bid_hourly for h in fleet.hosts.values() if not h.released)
        borrow = {m: self._shared_serves(m) for m in models}
        plan.update({
            "hourly_total": round(option["hourly"], 4),
            "pool_burn_now": round(burn_now, 4),
            "pool_burn_after": round(burn_now + option["hourly"], 4),
            "pool_burn_cap": self.config.limits.max_hourly_burn,
            "borrow_while_starting": any(borrow.values()),
            "borrow_by_model": borrow,
        })
        plan["refused"] = option["cap_refused"]
        return plan

    def _price(self, req: WorkloadRequest, sketch: Workload, placed: list[tuple[str, ...]], offers: list,
               builds: dict[str, str], cards: int, searched: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Its groups priced, one per model: each group's first host, its sizing and its hosts, and
        the expected cost of them all over the hours — or why it cannot be placed."""
        fleet = self.fleet
        groups = []
        for models in placed:
            group_builds = {m: builds[m] for m in models}
            policy = fleet.workload_policy(models, group_builds, cards, req.profile)
            policy = policy.model_copy(update={"min_reliability": max(policy.min_reliability, self.config.workloads.min_reliability)})
            ranked, rejected = rank_offers(
                [o.priced_for(policy.min_disk_gb) for o in offers], fleet._policy_with_avoided(policy),
                self.config.rented.bidding, req.hours, fleet.model_set_gb(models, group_builds),
                history=fleet.machine_history(), history_cfg=self.config.rented.history,
            )
            named = ", ".join(models)
            if not ranked:
                # A provider the search did not ask, selling none of the listings it is for, is
                # counted — never named: an application reads this too (D317).
                error = (searched or {}).get("error", fleet.last_offer_error)
                not_asked = (searched or {}).get("not_asked")
                return {
                    "refused": (f"no machine on the market passes the search for {named} ({len(offers)} seen"
                                + (f"; {error}" if error else "")
                                + (f"; {not_asked}" if not_asked else "") + ")"),
                    "rejected_by_reason": _count_reasons(rejected), "offers_passed": 0,
                }
            # As the rental will choose (D131): the least expected cost per worker-hour, of any kind
            # the request allows, across every provider.
            ordered, why = fleet.expected_costs(ranked, req.hours, sketch, models, group_builds)
            kind_reasons = why[:1]
            if not ordered:
                return {"refused": f"no machine holds {named} within every target", "offers_passed": len(ranked)}
            first = next(o for o, _ in ranked
                         if (o.connection, o.offer_id, o.interruptible)
                         == (ordered[0].connection, ordered[0].offer_id, ordered[0].interruptible))
            first_cost = ordered[0]
            if len(placed) > 1:
                kind_reasons = [f"{named}: {r}" for r in kind_reasons]
            card_workers, card_why = fleet._workers_for_card(first)
            sizing, curves, measured = [card_why], {}, True
            per_model = {}
            for model in models:
                target = sketch.target(model)
                at = fleet.model_at_latency(first.hardware, group_builds[model], target.latency_s, ceiling=card_workers)
                per_model[model] = min(card_workers, at.workers) if at.workers is not None else card_workers
                sizing += [f"{model}: {r}" if len(sketch.targets) > 1 else r for r in at.reasons]
                curves[model] = {str(k): v for k, v in at.curve.items()}
                measured = measured and at.measured and at.workers is not None
            per_host = per_model[models[0]]
            hosts = math_.hosts_at_start(sketch.target(models[0]).parallel, per_host)
            ready_h = math_.time_to_ready_hours(fleet.model_set_gb(models, group_builds), first.download_mbps,
                                                self.config.workloads.engine_load_s)
            # Each host priced at its own share of the group: an eviction of one of H hosts takes
            # 1/H of the capacity away, not all of it (the review's finding). Priced as one of
            # the whole group, a group with more hosts looked dearer than it is.
            if hosts > 1:
                # Against the same offers as before, so the capacity an eviction loses is priced at
                # the same on-demand rate; only this host's share of the group changes.
                shared, _ = fleet.expected_costs(ranked, req.hours, sketch, models, group_builds,
                                                 fixed_workers=per_host, have=per_host * (hosts - 1))
                first_cost = next((c for c in shared if (c.connection, c.offer_id, c.interruptible)
                                   == (first.connection, first.offer_id, first.interruptible)), first_cost)
            groups.append({
                "models": list(models), "builds": group_builds, "hosts_at_start": hosts, "workers_per_host": per_host,
                "cards_per_copy": cards, "sizing": sizing, "latency_curves": curves, "measured": measured,
                "kind_reasons": kind_reasons, "offers_passed": len(ranked),
                "first_host": {
                    "offer_id": first.offer_id, "machine": first.machine_id, "hardware": first.hardware,
                    "kind": "interruptible" if first.interruptible else "on_demand",
                    "hourly": round(first_cost.hourly, 4), "expected_per_worker_hour": first_cost.per_worker_hour,
                    "reasons": first_cost.reasons,
                },
                "hourly_total": round(hosts * first_cost.hourly, 4),
                "expected": first_cost.expected * hosts,
                "minutes_to_serve": round(ready_h * 60, 1),
            })
        return {
            "refused": None, "groups": groups, "hosts": sum(g["hosts_at_start"] for g in groups),
            "hourly": sum(g["hosts_at_start"] * g["first_host"]["hourly"] for g in groups),
            "expected": round(sum(g["expected"] for g in groups), 4),
            "offers_passed": min(g["offers_passed"] for g in groups),
        }

    @staticmethod
    def _rented_burst(req: WorkloadRequest) -> Any:
        from ..config import RentedBurst

        raw = (req.policy or {}).get("rented")
        return RentedBurst.model_validate(raw) if raw else None

    def _shared_serves(self, model: str) -> bool:
        """Can a starting workload borrow for this model: does a ready shared host serve it?"""
        if self.config.workloads.borrow_share <= 0:
            return False
        for host in self.supervisor.hosts.values():
            # Ready, and serving this model: a host is ready while any of its models is (D277).
            if host.state.value == "ready" and model in self.config.models_held_by(host.config) and host.serves(model):
                return True
        return any(
            h.state == "ready" and model in self.fleet.models_of(h) for h in self.fleet.hosts_of(None)
        ) if self.fleet is not None else False

    def full(self) -> Optional[str]:
        """Why no workload at all could be created now, without asking the market; or None."""
        open_now = [w for w in self.store.active() if w.state in ("preparing", "serving")]
        if len(open_now) >= self.config.workloads.max_open:
            return f"{len(open_now)} workloads are running, at the pool's limit of {self.config.workloads.max_open}"
        live = len([h for h in self.fleet.hosts.values() if not h.released]) + len(self.fleet.held_back_rows())
        reserved = self._reserved_hosts()
        if self.config.limits.max_rented_hosts - live - reserved <= 0:
            return (f"the pool has room for 0 more hosts: {self.config.limits.max_rented_hosts} at most, "
                    f"{live} rented, {reserved} reserved by workloads still starting")
        limits = self.config.limits
        if limits.max_hourly_burn is not None:
            burn = (sum(h.bid_hourly for h in self.fleet.hosts.values() if not h.released)
                    + self.fleet.held_back_burn())
            if burn >= limits.max_hourly_burn:
                return f"the pool already burns ${burn:.2f}/h, at its ${limits.max_hourly_burn:.2f} cap"
        return None

    def _cap_refusal(self, hosts: int, hourly: float, budget: float, hours: float) -> Optional[str]:
        limits = self.config.limits
        longest = self.fleet.max_lease_hours()
        if longest is not None and hours > longest:
            # Said to applications too (a program's plan): how long, never where the pool rents.
            return (f"a workload here runs at most {longest:g}h, not {hours:g}h: where it would rent, no "
                    "dead-man timer could stop a host billing")
        full = self.full()
        if full is not None:
            return full
        live = len([h for h in self.fleet.hosts.values() if not h.released]) + len(self.fleet.held_back_rows())
        room = limits.max_rented_hosts - live - self._reserved_hosts()
        if hosts > room:
            return (
                f"it starts on {hosts} host(s), and the pool has room for {max(0, room)}: {limits.max_rented_hosts} "
                f"at most, {live} rented, {self._reserved_hosts()} reserved by workloads still starting"
            )
        if limits.max_hourly_burn is not None:
            burn = (sum(h.bid_hourly for h in self.fleet.hosts.values() if not h.released)
                    + self.fleet.held_back_burn())
            if burn + hosts * hourly > limits.max_hourly_burn:
                return (
                    f"its {hosts} host(s) at ${hourly:.3f}/h would take the pool's burn to "
                    f"${burn + hosts * hourly:.2f}/h, above the ${limits.max_hourly_burn:.2f} cap"
                )
        if budget < hourly * hosts:
            return f"a budget of ${budget:.2f} does not pay for one hour of its {hosts} host(s) at ${hourly:.3f}/h"
        return None

    # --- creating, changing, ending ---

    async def create(
        self, req: WorkloadRequest, confirm_max_spend: Optional[float] = None, *,
        key_hash: Optional[str] = None, provisioner: Optional[str] = None,
        idle_end_minutes: Optional[float] = None, may_borrow: bool = True,
        policy: Optional[dict[str, Any]] = None,
    ) -> tuple[Workload, Optional[str], dict]:
        """Create it: (the workload, its key — None where the program made its own and sent only
        the hash —, the plan)."""
        if policy is None:
            policy = req.policy
        req = dataclasses.replace(req, policy=policy)
        async with self._creating:
            # Planned inside the lock, so its name check and its caps see every workload created
            # before it — including one whose plan was awaiting the market a moment ago. The
            # readback is the plan check's, not stored with the workload.
            plan = await self._plan(req)
            if plan["refused"]:
                raise WorkloadRefused(plan["refused"])
            self.check_policy(req.all_targets, policy or {})
            budget = plan["max_spend"]
            if provisioner is not None and plan["budget_derived"]:
                raise WorkloadRefused("a program must say what it will spend: send max_spend")
            plan["may_borrow"] = bool(may_borrow)
            if plan["budget_derived"] and (confirm_max_spend is None or abs(confirm_max_spend - budget) > 0.005):
                raise WorkloadRefused(
                    f"no budget was typed; the derived one is ${budget:.2f}. Send it back as confirm_max_spend to accept it"
                )
            now = time.time()
            lease_id = f"lease-{uuid.uuid4().hex[:8]}"
            targets = req.all_targets
            groups = tuple(Group(
                models=tuple(g["models"]), builds=dict(g["builds"]), hosts_at_start=int(g["hosts_at_start"]),
                workers_per_host=int(g["workers_per_host"]), cards_per_copy=int(g["cards_per_copy"]),
            ) for g in plan["groups"])
            machines = req.on_machines
            workload = Workload(
                name=req.name, model=targets[0].model, builds=dict(plan["builds"]),
                latency_s=min(t.latency_s for t in (machines or targets)),
                # With no machine there is nothing to prepare: it serves from the start (D165).
                parallel=req.total_parallel, kind=req.kind, lease_id=lease_id,
                state="preparing" if machines else "serving",
                workers_per_host=plan["workers_per_host"], hosts_at_start=plan["hosts_at_start"], plan=plan,
                created_at=now, updated_at=now, ends_at=now + req.hours * 3600,
                provisioner=provisioner, idle_end_minutes=idle_end_minutes,
                targets=targets, groups=groups, policy=dict(policy or {}),
            )
            # The row first: a name taken meanwhile fails here, before any spending authority
            # exists. The lease second, under the id the row already names.
            try:
                self.store.create(workload)
            except Exception as exc:  # noqa: BLE001 - a unique name, lost to another creation
                raise WorkloadRefused(f"workload {req.name!r} could not be recorded: {exc}") from exc
            try:
                if machines:
                    # Through the fleet: a lease longer than the dead-man timer covers is refused there.
                    # Its workers are every model's answers at once: the lease bounds its groups together.
                    lease = self.fleet.open_lease(
                        workers=req.total_parallel, max_hours=req.hours, max_spend=budget, allow_rent=True,
                        workload=req.name, lease_id=lease_id,
                    )
                else:
                    # Nothing to rent: a lease that cannot rent, for its hours alone — its key's life,
                    # its end. Its spending is held against the pool's hosted budget (D165).
                    lease = self.supervisor.leases.open(
                        workers=0, max_hours=req.hours, max_spend=None, allow_rent=False,
                        workload=req.name, lease_id=lease_id,
                    )
            except LeaseRefused as exc:
                self.store.set_state(req.name, "ended")
                raise WorkloadRefused(str(exc)) from exc
            self.store.set_ends_at(req.name, lease.opened_at + req.hours * 3600)
            if key_hash is not None:
                # The program made the key and sent its hash: the plaintext never reaches the pool.
                key_id, key = self.store.add_key_hash(req.name, key_hash), None
            else:
                key_id, key = self.store.mint_key(req.name)
        self.supervisor.events.record(
            "workload_created",
            f"workload {req.name}: "
            # Every model not served by hosted APIs alone: a workload on reserved workers rents for
            # none of them, and is still named by them.
            + "; ".join([f"{t.model} at {t.parallel} at once, {t.latency_s:g}s p95"
                         + (f", a run ended past {t.max_run_s:g}s" if t.max_run_s is not None else "")
                         for t in req.all_targets if t.model not in req.hosted_alone]
                        + ([f"{', '.join(req.hosted_alone)} by hosted APIs alone"] if req.hosted_alone else []))
            + (f", for {req.hours:g}h — {plan['hosts_at_start']} host(s)"
               + (f" in {len(plan['groups'])} groups" if len(req.on_machines) > 1 else f" at {plan['workers_per_host']} each")
               + f", up to ${budget:.2f}" if req.on_machines else f", for {req.hours:g}h — no machine rented"),
            numbers={"workload": req.name, "key_id": key_id, "plan": plan, "provisioner": provisioner},
            lease_id=lease.lease_id,
        )
        return self.store.get(req.name), key, plan

    def get(self, name: str) -> Workload:
        workload = self.store.get(name)
        if workload is None:
            raise WorkloadRefused(f"no workload {name!r}")
        return workload

    def extend(self, name: str, *, hours: Optional[float] = None, max_spend: Optional[float] = None,
               confirm: bool = False, confirm_hours: bool = False) -> Workload:
        """More hours and/or a new dollar cap: a raise of its lease, typed twice as D49 requires."""
        workload = self.get(name)
        if workload.state not in ("preparing", "serving"):
            raise WorkloadRefused(f"workload {name!r} is {workload.state}; create a new one")
        lease = self.supervisor.leases.get(workload.lease_id)
        if lease is None or not lease.is_open:
            raise WorkloadRefused(f"workload {name!r}'s lease is closed")
        if hours is not None and hours <= 0:
            raise WorkloadRefused("add a positive number of hours")
        # Each raise is confirmed on its own (D49): typing the budget again says nothing about
        # the hours, nor the other way round.
        if hours and not confirm_hours:
            raise WorkloadRefused("adding hours raises the time limit: type the hours again to confirm")
        if max_spend is not None and max_spend > lease.max_spend and not confirm:
            raise WorkloadRefused("raising the dollar cap must be confirmed: type the new value again")
        longest = self.fleet.max_lease_hours() if self.fleet is not None else None
        if hours and longest is not None and lease.max_hours + hours > longest:
            raise WorkloadRefused(f"{self.fleet._without_deadman()}, so a lease runs at most "
                                  f"{longest:g}h, not {lease.max_hours + hours:g}h")
        try:
            changed = self.supervisor.leases.tighten(
                lease.lease_id,
                max_hours=lease.max_hours + hours if hours else None,
                max_spend=max_spend,
                loosen=True,
            )
        except LeaseRefused as exc:
            raise WorkloadRefused(str(exc)) from exc
        self.store.set_ends_at(name, changed.opened_at + changed.max_hours * 3600)
        # The hold on every host follows the lease it was extended for (D49).
        for host in self.fleet.hosts_of(name):
            if host.hold_until is not None:
                host.hold_until = changed.opened_at + changed.max_hours * 3600
        self.supervisor.events.record(
            "workload_extended",
            f"workload {name}: now {changed.max_hours:g}h and up to ${changed.max_spend:.2f}",
            numbers={"workload": name, "max_hours": changed.max_hours, "max_spend": changed.max_spend},
            lease_id=lease.lease_id,
        )
        return self.get(name)

    def end(self, name: str, reason: str = "ended by the operator") -> Workload:
        workload = self.get(name)
        if workload.state in ("ending", "ended"):
            return workload
        lease = self.supervisor.leases.get(workload.lease_id)
        if lease is not None and lease.is_open:
            self.supervisor.leases.close(lease.lease_id, f"workload {name} {reason}")
        self._ending(workload, reason)
        return self.get(name)

    # --- its spending policy (D165) ---

    def check_policy(self, targets: Sequence[ModelTarget], policy: dict[str, Any]) -> None:
        """A policy the workload's models can be served under (D165):

        - a hosted burst, where the pool has a hosted budget to pay it from (`pool.bursts.hosted`)
          and some hosted API this pool has serves one of its models — else the app would wait for
          a spill that never comes;
        - a model served by hosted APIs alone needs a hosted burst, and a hosted API serving it:
          it has nothing else;
        - a rented burst needs a model that runs on machines: it adds hosts beyond their base."""
        models = [t.model for t in targets]
        alone = [t.model for t in targets if not t.on_machines]
        hosted = [h for h in self.config.hosts if h.kind == "hosted" and not h.disabled]
        served = {m for h in hosted for m in self.config.models_held_by(h)}
        if alone and not policy.get("hosted"):
            raise WorkloadRefused(
                ", ".join(repr(m) for m in alone) + " is served by hosted APIs alone (parallel 0), so it needs a "
                "hosted burst: bursts.hosted")
        if policy.get("hosted") and self.config.pool.bursts.hosted is None:
            raise WorkloadRefused("a hosted burst is paid from the pool's hosted budget, and this pool has none "
                                  "(pool.bursts.hosted): no hosted API is reached")
        unserved = [m for m in alone if m not in served]
        if unserved:
            raise WorkloadRefused("no hosted API in this pool serves " + ", ".join(repr(m) for m in unserved)
                                  + ", and parallel 0 has nothing else to serve it")
        if policy.get("rented") and not any(t.on_machines for t in targets):
            raise WorkloadRefused("a rented burst adds hosts beyond a base on machines, and none of its models runs "
                                  "on one (every parallel is 0)")
        if policy.get("hosted") and not any(m in served for m in models):
            raise WorkloadRefused(
                "no hosted API in this pool serves " + ", ".join(repr(m) for m in models)
                + "; a hosted burst would have nothing to spend on"
            )

    def set_policy(self, name: str, policy: dict[str, Any], by: str = "the operator") -> Workload:
        """Replace a running workload's spending policy. Takes effect at the router's next look at
        the workload table; what it already spent today and this month still counts."""
        workload = self.get(name)
        if workload.state not in ("preparing", "serving"):
            raise WorkloadRefused(f"workload {name!r} is {workload.state}; its policy can no longer change")
        self.check_policy(workload.targets, policy)
        self.store.set_policy(name, policy)
        self.supervisor.events.record(
            "workload_policy",
            f"workload {name}: {describe_policy(policy)} (set by {by})",
            numbers={"workload": name, "policy": policy, "by": by}, lease_id=workload.lease_id,
        )
        return self.get(name)

    def hosted_spend(self, name: str) -> dict[str, float]:
        """What the workload spent on hosted APIs today and this month (UTC)."""
        from ..db import RequestLog
        from ..router.budgets import period_starts

        day, month = period_starts()
        log = RequestLog(self.supervisor.db)
        return {"today": round(log.hosted_spend_of([name], day), 6),
                "this_month": round(log.hosted_spend_of([name], month), 6)}

    def rotate_key(self, name: str) -> tuple[str, str]:
        workload = self.get(name)
        if workload.state not in ("preparing", "serving"):
            raise WorkloadRefused(f"workload {name!r} is {workload.state}; its keys reach nothing")
        if workload.provisioner is not None:
            raise WorkloadRefused(
                f"workload {name!r} was made by a program, which holds its only key; it makes a new workload instead"
            )
        grace = self.config.workloads.rotation_grace_minutes * 60
        key_id, key = self.store.rotate_key(name, grace)
        self.supervisor.events.record(
            "workload_key_rotated",
            f"workload {name}: a new key; the old one works for {grace / 60:g} more minutes",
            numbers={"workload": name, "key_id": key_id},
        )
        return key_id, key

    def _ending(self, workload: Workload, reason: str) -> None:
        # The keys are not expired: the router refuses every request of a workload that is not
        # preparing or serving, and a key it still recognises lets it say why — "this workload
        # has ended" — where an expired one could only say "unknown key" (workloads.md §3).
        self.store.set_state(workload.name, "ending")
        self.supervisor.events.record(
            "workload_ending", f"workload {workload.name}: {reason}; its hosts drain and its key reaches nothing",
            numbers={"workload": workload.name}, lease_id=workload.lease_id,
        )

    # --- every pass ---

    def _idle_past(self, workload: Workload, now: float) -> Optional[float]:
        """Minutes a program's workload has gone unused past its cutoff, or None (D117).

        Only once serving — with several models, once every group has a host (D118) — and counted
        from the later of its last request and the moment it began serving: a program waiting for
        a slow preparation is not idle, and polls for its state write nothing a cutoff could read.
        A program that dies while its workload prepares is bounded by the lease, as an operator's
        is, whether none of its groups came up or only some did."""
        if workload.provisioner is None or workload.state != "serving":
            return None
        # A request still being answered is use: the log is written when one finishes, and an
        # answer can take longer than the cutoff.
        counters = self.supervisor.counters.all()
        hosts = self.fleet.hosts_of(workload.name) if self.fleet is not None else []
        mine = [counters[h.host_id] for h in hosts if h.host_id in counters]
        if any(c.busy > 0 for c in mine):
            return None
        cutoff = (workload.idle_end_minutes or 15.0) * 60
        last = self.supervisor.db.query(
            "SELECT MAX(ts) AS t FROM request_log WHERE workload = ?", (workload.name,))[0]["t"]
        started = max((c.last_request_at or 0.0 for c in mine), default=0.0)
        start = max(last or 0.0, started, workload.serving_at or workload.updated_at)
        return (now - start - cutoff) / 60 if now - start > cutoff else None

    async def advance(self) -> list[Workload]:
        """Move every workload along, and return the ones the fleet should serve this pass."""
        now = time.time()
        for workload in self.store.active():
            if self._idle_past(workload, now) is not None:
                # A program that stopped using its workload ends it — or a crashed one would keep
                # its floor, and spend its whole budget (D117).
                self.end(workload.name, f"unused for {(workload.idle_end_minutes or 15):g} minutes")
        for workload in self.store.active():
            lease = self.supervisor.leases.get(workload.lease_id)
            hosts = self.fleet.hosts_of(workload.name) if self.fleet is not None else []
            if (not workload.on_machines and workload.state in ("preparing", "serving") and lease is not None
                    and lease.is_open and lease.expired()):
                # Its lease rents nothing, so the fleet's pass never looks at it — and a pool
                # serving by hosted APIs alone may have no fleet at all. Its hours end here.
                self.supervisor.leases.close(lease.lease_id, "time limit reached")
                lease = self.supervisor.leases.get(workload.lease_id)
            if workload.state in ("preparing", "serving") and (lease is None or not lease.is_open):
                self._ending(workload, f"its lease closed ({lease.closed_reason if lease else 'gone'})")
                continue
            ready_groups = [g for g in workload.groups
                            if any(h.state == "ready" for h in hosts if g.holds(h.models))]
            if workload.state == "preparing" and len(ready_groups) == len(workload.groups):
                # Serving once every model has a host of its own: until then a model still coming
                # up borrows where it may (D118).
                self.store.set_state(workload.name, "serving")
                self.supervisor.events.record(
                    "workload_serving",
                    f"workload {workload.name}: "
                    + ("its first host is ready" if len(workload.groups) == 1 else "every group of its hosts is ready")
                    + "; borrowing stops",
                    numbers={"workload": workload.name}, lease_id=workload.lease_id,
                )
            elif workload.state == "ending" and not hosts:
                self.store.set_state(workload.name, "ended")
                self.supervisor.events.record(
                    "workload_ended", f"workload {workload.name}: its last host is gone",
                    numbers={"workload": workload.name}, lease_id=workload.lease_id,
                )
        current = self.store.active()
        return [w for w in current if w.state in ("preparing", "serving", "ending")]

    def now_line(self, workload: Workload, hosts: Sequence[Any]) -> dict[str, Any]:
        """The Now line: what serves it now and where the next request would go (its route,
        `X-GPM-Route`), and how far preparation is."""
        if workload.state not in ("preparing", "serving"):
            return {"said": f"{workload.state.capitalize()}.", "next": None}
        planned = sum(g.hosts_at_start for g in workload.groups)
        base_ready = len([h for h in hosts if h.state == "ready" and not h.burst])
        if all(not t.on_machines for t in workload.targets):
            next_, said = "when_full/hosted", "Served by hosted APIs alone."
        elif workload.state == "preparing":
            elapsed = (time.time() - workload.created_at) / 60
            left_ready = max(0.0, float((workload.plan or {}).get("minutes_to_serve") or 0) - elapsed)
            ready_part = f"{base_ready} of {planned} rented machine(s) ready (about {left_ready:.0f} min)"
            if (workload.plan or {}).get("may_borrow", True) and self.config.workloads.borrow_share > 0:
                next_, said = "until_ready/shared", f"Borrowing until ready: {ready_part}."
            elif (workload.policy or {}).get("hosted"):
                next_, said = "until_ready/hosted", f"Covered by its hosted burst until ready: {ready_part}."
            else:
                next_, said = "waits for its machines", f"Preparing: {ready_part}; requests wait."
        else:
            next_, said = "steady/rented", f"Steady: {base_ready} of {planned} rented machine(s) ready."
        tail = []
        for stop in (self.fleet.stops_of(workload.lease_id, workload.name) if self.fleet is not None else []):
            # Its machines fail the same way, one after another: none is rented until it is acted on
            # (D313).
            tail.append(stop["said"][0].upper() + stop["said"][1:] + ".")
        tail.append(f"Next request: {next_}.")
        return {"said": " ".join([said, *tail]), "next": next_}

    def view(self, workload: Workload) -> dict[str, Any]:
        """What the operator sees: the workload, its hosts, its spend against its cap, and how
        its answers compare with its target — never a key."""
        lease = self.supervisor.leases.get(workload.lease_id)
        hosts = self.fleet.hosts_of(workload.name) if self.fleet is not None else []
        spent = self.fleet.lease_spend(lease)[0] if (self.fleet is not None and lease is not None) else 0.0
        rows = self.supervisor.db.query(
            "SELECT latency_ms, model_requested FROM request_log WHERE workload = ? AND outcome = 'ok' "
            "AND latency_ms IS NOT NULL "
            "ORDER BY id DESC LIMIT 2000",
            (workload.name,),
        )
        several = len(workload.targets) > 1
        refused = self.supervisor.db.query(
            "SELECT COUNT(*) AS n FROM request_log WHERE workload = ? AND status_code >= 500", (workload.name,),
        )[0]["n"]
        borrowed = self.supervisor.db.query(
            "SELECT COUNT(*) AS n FROM request_log WHERE workload = ? AND borrowed = 1", (workload.name,),
        )[0]["n"]
        latencies = [r["latency_ms"] / 1000 for r in rows]
        by_model = {}
        for target in workload.targets:
            # Each model's own window: a busy model must not crowd a quiet one out of the answers.
            if not target.on_machines:
                # Served by hosted APIs alone (D165): no latency target to meet.
                by_model[target.model] = {"count": None, "latency_s": None, "parallel": 0, "p95_s": None,
                                          "meets_target": None, "hosted_alone": True}
                continue
            mine = [r["latency_ms"] / 1000 for r in self.supervisor.db.query(
                "SELECT latency_ms FROM request_log WHERE workload = ? AND model_requested = ? AND outcome = 'ok' "
                "AND latency_ms IS NOT NULL "
                "ORDER BY id DESC LIMIT 2000", (workload.name, target.model))] if several \
                else [r["latency_ms"] / 1000 for r in rows]
            by_model[target.model] = {
                "count": len(mine), "latency_s": target.latency_s, "parallel": target.parallel,
                "p95_s": round(math_.p95(mine), 3) if mine else None,
                "meets_target": (math_.p95(mine) <= target.latency_s) if mine else None,
            }
        ready_models = {m for h in hosts if h.state == "ready" for m in h.models}
        borrowing_models = [
            m for m in workload.models
            if workload.state == "preparing" and (workload.plan or {}).get("may_borrow", True)
            and not workload.hosted_alone(m)
            and m not in ready_models and self._shared_serves(m)
        ]
        return {
            **{k: v for k, v in workload.as_dict().items() if k != "plan"},
            "plan": workload.plan,
            # What serves it now, and where the next request goes.
            "now": self.now_line(workload, hosts),
            # What its hosted burst has spent, from the pool's hosted budget (D165).
            "hosted_spend": self.hosted_spend(workload.name) if workload.policy.get("hosted") else None,
            # What its rented burst's hosts cost, today and this month, and how many it holds (D165).
            "rented_burst": ({**{k: round(v, 4) for k, v in self.fleet.burst_spent(workload.lease_id).items()},
                              "hosts": len([h for h in hosts if h.burst])}
                             if workload.policy.get("rented") and self.fleet is not None else None),
            # Its groups that rent no more machines, the same preparation failure having come back on
            # machine after machine, in the machine's own words, until it is extended or made again,
            # or the configuration applied (D313).
            "renting_stopped": (self.fleet.stops_of(workload.lease_id, workload.name)
                                if self.fleet is not None else []),
            # While it starts: are its requests served on shared hosts, or refused until then?
            # Per model (D118): borrowing while none of its own hosts holding it is ready.
            "borrowing_models": borrowing_models,
            "borrowing": bool(borrowing_models),
            "hosts": [
                {"host_id": h.host_id, "state": h.state, "workers": h.workers, "hardware": h.offer.hardware,
                 "kind": "interruptible" if h.interruptible else "on_demand", "hourly": round(h.bid_hourly, 4),
                 "priced": ("bid" if h.offer.bidding else "spot") if h.interruptible else "on_demand",
                 "connection": h.connection_name,
                 "models": list(h.models),
                 "burst": h.burst,
                 # Where its models came from: a sibling, the hub (D116).
                 "models_source": h.models_source}
                for h in hosts
            ],
            "lease": {
                "lease_id": workload.lease_id,
                "open": bool(lease and lease.is_open),
                "max_spend": lease.max_spend if lease else None,
                "spent": round(spent, 4),
                "hours_left": round(lease.hours_left(), 3) if lease and lease.is_open else 0.0,
                # While it is open: per connection, where it is ended — its cap less that
                # provider's margin — and why, in a sentence (D318). None with no dollars.
                **({"stops_at": {name: round(stop, 4) for name, stop in self.fleet.stops_at(lease).items()},
                    "stop_line": self.fleet.stop_line(lease)}
                   if self.fleet is not None and lease is not None and lease.is_open and lease.max_spend > 0
                   else {"stops_at": None, "stop_line": None}),
            },
            "answers": {
                "count": len(latencies),
                "p95_s": round(math_.p95(latencies), 3) if latencies else None,
                # With several models, each against its own target (D118): one mixed p95 against
                # the tightest target says nothing true about either.
                "meets_target": (
                    all(m["meets_target"] for m in by_model.values() if m["meets_target"] is not None)
                    if any(m["meets_target"] is not None for m in by_model.values()) else None
                ) if several else ((math_.p95(latencies) <= workload.latency_s)
                                   if latencies and workload.on_machines else None),
                "refused": int(refused),
                "borrowed": int(borrowed),
                "by_model": by_model,
            },
            "keys": self.store.keys(workload.name),
        }


def _count_reasons(rejected: dict[str, list[str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for reasons in rejected.values():
        for reason in reasons:
            name = reason.split(":", 1)[0]
            counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))
