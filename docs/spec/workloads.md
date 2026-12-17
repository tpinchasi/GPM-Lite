# Specification — Workloads

> Status: **built** (D115, D117), with several models per workload (D118, §12), tested against
> the fake provider. The first
> provider (Vast) does not yet offer copies to the pool (§6): they stay off there until checked
> live.

A **workload** is a named unit inside one pool that owns one to four models (§12), a lease, its own rented
hosts, its own key, and its own sizing and machine choice. Several workloads run side by side in
the one router and the one supervisor, and are kept apart by construction: a workload's key
reaches only that workload's hosts (and, while they prepare, a bounded share of the shared
ones); a workload's lease pays only for that workload's hosts; nothing a workload does can
loosen a cap of the pool's.

The pool as configured before workloads existed is the **shared workload**: the configured
hosts, the hosts rented under leases opened with `gpm lease open`, reached with the app keys.
It is always there, and it needs no change to keep working exactly as it did.

## 1. What a workload holds

| | |
|---|---|
| `name` | Plain, unique in the pool; part of the host labels and the log |
| `profile` | The model profile its hosts are bought as (hosts-routing-capacity.md §3.1): one model and its build, for the engine its machines run (D211); a workload naming a profile serves that profile's one model. Named on the create — by the operator (`--profile`, the console's *Profile*) or by a program (`profile=`, §11) — or, without one, each model's machines get the catalog's first build of it for `rented.engine`. Kept in its plan (`plan.profile`): its machines start from the profile's own image with its engine options where it has them (`rented.profile_images`, `rented.profile_engine_options`), and its plan and rental are refused where every image they could start from is known not to load a build's architecture, as the shared lease's machines of the profile are (D366, D369) |
| `models` | One to four, each with its own `latency_s` and `parallel` (§12, D118), and optionally `max_run_s`. With one, the rows below are that model's |
| `latency_s` | The whole answer, at p95, measured where the router hands the response to the app — after buffering, for a host that buffers (app-contract.md §5.1). Time to first byte is not a target: buffered delivery already makes it the whole generation |
| `parallel` | How many answers at once it must serve: the lease's `workers`, the ceiling of its scaling |
| `max_run_s` | The longest one run of the model may take (D314): seconds above 0, at most 604,800 (7 days), or `unlimited`; unset, no limit. Given on the create, and fixed for the workload's life: `--max-run`, `max_run_s` in `POST /pool/workloads` and the SDK's `workload()`, the console's *Longest run (s)*. Counted from when the router sends a request to an engine until its answer has all come back; past it the router ends the request to the engine — which stops it, as when a caller goes — and answers `504 run_limit_exceeded`, or cuts a stream already begun (app-contract.md §5 rule 6). Not run again. It is also how long the router waits for the model's whole answer, longer or shorter than `pool.upstream_read_timeout_s`; unset, that wait is learned (app-contract.md §5 rule 7, D321). A machine's `models` entry for the model may set its own, which wins on that machine (hosts-routing-capacity.md §3). **The shared workload's** are in the pool's file, `pool.max_run_s`: a model of `pool.model_set` to seconds or `unlimited` — a model it does not serve is refused there, and a model that leaves the set (off its last machine, say) takes its entry with it in the same write. A request naming one of a model's builds by its tag is held to the model's limit. |
| `lease` | Its spending authority: `workers = parallel`, `max_hours`, `max_spend`, `allow_rent`, opened by the create command and bound to the workload. Every rule of supervisor.md §2 applies; a lease that can rent must carry a dollar cap |
| `key` | Its own bearer key, `gpmw_…`, minted at creation, stored hashed, valid while the lease is open |
| `hosts` | The rented hosts bought for it. A workload owns no configured host; local and fixed hosts belong to the shared workload |
| `state` | `preparing` (some model without a ready host of its own; that model borrows) → `serving` → `ending` (lease closed or expired; draining) → `ended` |

## 2. Creating one

```
gpm workload plan   research-run --model gemma4:31b --latency 20 --parallel 16 --hours 6   # spends nothing
gpm workload create research-run --model gemma4:31b --latency 20 --parallel 16 --hours 6 \
                    [--max-run <seconds | unlimited>] \
                    [--max-spend 25.00 | --confirm-max-spend <the proposed one>] \
                    [--profile chat-fp8] [--kind roi|on_demand|interruptible]
```

Also `POST /pool/workloads` with the same fields, admin key only. The command does, and prints,
these steps — and does nothing until the budget is confirmed:

1. **The profile.** `--profile` names one, which must hold the workload's model — a profile holds
   one model, so a workload naming one serves that model alone; otherwise each model's machines
   get the catalog's first build of it for `rented.engine`. Refused where no build exists
   (D98's rule); where a defined profile holds the model, the refusal names it ("name a profile
   that holds it: images"), and where the workload names several models, says no profile holds
   them all. The model is one
   of the pool's set, or a **workloads-only** catalog entry (`workloads_only: true`): outside the
   set, so the shared hosts never fetch it and an app key is told it is not in the pool (404),
   never that it exists. `POST /pool/config/models` adds one with `workloads_only: true`.
2. **Workers per host at the latency.** The most answers one host of a card class may serve at
   once and still meet `latency_s` at p95: read from the request log for that (hardware, model)
   where the pool has served it at that concurrency, else the card's capacity profile number with
   the target marked **unmeasured** in the plan. A concurrency that met the target is a floor,
   not a ceiling: only a level measured above it that missed the target caps the number, and
   otherwise the card's number is used, unmeasured beyond it (D156). It is what the host runs, and automatic
   adjustment (D67) does not climb past it.
3. **Hosts at the start** `= ceil(parallel ÷ workers per host)`.
4. **The budget.** `--max-spend` typed, or derived: hosts × hours × the hourly price of the first
   host the plan would rent × 1.25 — with several groups, the sum over them of each group's
   hosts × its first host's price, × hours × 1.25 (§12) — shown, and accepted only by sending it back
   (`--confirm-max-spend`, or typed again in the console), as every loosening is.
5. **The lease** is opened, bound to the workload. Its hosts are searched for with the profile's
   card and disk minimums (D111) and the reliability floor `workloads.min_reliability`; download
   speed enters through the rental-kind rule (§5), which prices a slow machine's replacement.
6. **The key** is minted and shown **once**, with what the app owner needs:

   ```
   base_url:  https://pool.example.net:8090/v1
   api_key:   gpmw_…              (shown once; `gpm workload rotate-key <name>` mints another)
   ```

   Where the listener's certificate is not a public one, the client must also be given its CA.

7. **The plan**: hosts at the start, their kind and price, the budget, and when the workload
   can serve — the time to ready of a host of that class, from the history where there is one.

A workload whose start would cross a pool cap — `max_rented_hosts`, `max_hourly_burn`,
`workloads.max_open` — is refused at creation with the numbers, not started and starved.

## 3. The key and the entry point

- **One listener, the key picks the workload.** Every app dials the same URL. A `gpmw_` key is
  looked up by its hash in the `workload_keys` table (owned by the supervisor, read by the router
  as it reads the host table); the request is then that workload's. An app key is the shared
  workload's, as before — the configured one, or a named one (`app_keys`, D193), whose app's name
  the request log keeps so several apps on the shared workload are counted apart; a named key
  reaches exactly what the app key does. An unknown key, or a rotated-out one past its grace, is `401`.
- A path prefix `/w/<name>/v1/…` may be used and means the same; it is refused (`403`) when the
  key is another workload's, so a misconfigured client fails loudly rather than serves quietly.
- **The key reaches nothing else.** Not the control API, not the console, not the shared hosts
  beyond §4's borrowing. The admin key manages workloads; an app key cannot reach a workload's
  hosts. Off loopback the listener requires TLS, as always (app-contract.md §3). There is no
  client certificate per workload: most chat front-ends cannot carry one, every one can carry
  `base_url` + `api_key`.
- `gpm workload rotate-key <name>` mints a second key; the old one is valid for
  `workloads.rotation_grace_minutes` (default 30), so a running app is switched without a gap.
- From the lease's end — its time run out, whether or not the supervisor has noticed yet — or
  once the workload is `ending`, requests are refused `503 workload_ended`, with no
  `Retry-After`, and the app is told so in words. The key still identifies the workload so that
  it can say so.
- `GET /pool/status` with a workload key reports **that workload's** view — its hosts, its models,
  the delivery policy (the SDK sizes its budget from it, unchanged), its state and whether it is
  borrowing — never the whole pool. Its `models` and `best` (app contract §3, D345, D350)
  are its own models' and **its own best model per operation and language**: `workloads.best.<name>`
  in the pool's file, each operation it names replacing the pool's whole entry, the pool's
  (`pool.best`) kept for the others where the workload serves that model
  (hosts-routing-capacity.md §3.2). A workload whose entry names a model it would not serve is
  refused when it is created — any model of an ordered list (D362) — naming the model, the
  operation and the workload. The key decides
  which models an app may use; the operator's best says which it should, and a request still names
  its model.

The client SDK needs no change: a workload is `PoolClient(base_url, api_key)`.

## 4. Routing and borrowing

Routing (hosts-routing-capacity.md §5) gains one step before the tiers: **the request's
workload decides which hosts are eligible at all.**

- A workload's request goes to that workload's `ready` hosts that hold the model. They are all
  rented, so they sit in one tier; the least-loaded takes it; all busy → the queue, first come
  first served, as before.
- **Borrowing, only while preparing.** While the workload has no ready host of its own holding the
  requested model (per model, §12), requests for that model may go to the shared workload's ready
  hosts that serve the model — after the shared
  workload's own requests, never before them, and never more than `borrow_share` (default 0.25)
  of the shared workload's ready workers at once — **for every borrowing workload together**, so
  three workloads starting at once cannot take three quarters — rounded down, at least one where
  the share rounds to nothing. A borrower does not take a shared worker that a queued shared
  request could use; a shared request that stops waiting (served, timed out, gone) wakes the
  borrowers it held back. The shared workload does not scale up for lent work: a host's borrowed
  workers are published apart from its own, and a workload's request never asks the shared lease
  for a machine for a model only a rented machine serves — only the shared workload's own requests
  do (D315, [supervisor.md](supervisor.md) §5.2). The moment one host of the workload holding the model is
  ready, borrowing for that model stops and its requests queue on the workload's own hosts: a
  workload that could always borrow would have no reason to be sized.
- The shared workload never borrows. Two workloads never see each other's hosts.
- Every request is logged with its workload; the borrowed ones are marked, so the shared
  workload's operator sees what was lent and the workload's owner sees what was borrowed.

## 5. Sizing, scale-up and the machine choice

**Start, and a floor.** A workload's `hosts at the start` is a floor for its whole lease: while
it has fewer (at creation, after an eviction, after one is given up) the gap is rented at once,
each host through the whole offer pipeline and re-checked against every cap on its own
(supervisor.md §6.1). No traffic is needed for this — a workload with no host has none to show.
Idle hosts are never reaped below the floor. This amends D66's "the first round is one host"
for workloads; the shared workload is unchanged.

**Scale-up** is dynamic allocation (supervisor.md §5.1) inside the workload's lease: measured
load — its own hosts' busy workers and its own requests that waited — above the floor, then the
ramp, up to `parallel` workers and the lease's dollars and hours — beyond `parallel` only through
a rented burst (§13). A workload host's workers are
fixed at what meets the latency on its class of machine: automatic adjustment (D67) does not
climb past it. The number is worked out per offer when a host is rented; the one the plan shows
is for the first host's class.

**The machine choice** is the offer pipeline per workload, with one added, deterministic stage
between the rule ranking and the advisor (D69's order, D70's place): **the rental-kind rule**.
For each machine the rules accepted it computes, for the hours left in the lease `H`:

```
cost_on_demand = on_demand_all_in × H
cost_bid       = bid_all_in × H  +  P_evict(H) × (time_to_ready × bid_all_in + lost_work)
```

- `P_evict(H)` is the machine's eviction rate per rented hour from the machine history (D69),
  or `workloads.eviction_prior_per_hour` where the machine has none;
- `time_to_ready` is measured for the machine or the class where the history has it, else the
  model's size over the offer's download speed (as measured, D208) plus the engine's load time;
- `lost_work` is the answers in flight on one host, priced at their mean generation time — a
  host with siblings loses a share of the workload's throughput, a lone host loses all of it.

An offer is known by its id *and* its kind: a provider may list one machine's bid and its fixed
price under one id (D127). It chooses the cheaper kind and **returns its reasons** — both numbers and every input — and
the supervisor clamps and re-checks as it does for every strategy. `--kind on_demand` or
`interruptible` at creation fixes the kind instead; `roi` is the default. A common rule of
thumb — on-demand for the first host, bids for the scale-up — is what the numbers usually
give, not a rule of its own: the first host carries the whole run and nothing shares its work.

The advisor (S3), when it exists, chooses among the same candidates after this stage, with the
same reasons in hand, and may decline them all inside its bounds. Nothing here changes it.

## 6. The models on a new host (D116)

Preparing a host means getting its models onto its disk. Two ways, tried in this order, each a
provider capability the fake provider implements and each recording what it did and how long
it took, so the history shows what each saved:

1. **A copy from a sibling.** With a ready host of the workload, the provider copies the models
   directory from it to the new instance before the agent is asked to fetch. The agent's fetch
   then finds every file and the complete marker already there and holds the model at once.
   **The agent's protocol is unchanged**: the pool still names hub repositories, never a URL or a
   path; the copy is the provider's own operation between two of its instances, asked of the
   provider's API, with the pool's per-host key and never an account credential on any host.
2. **The hub**, as today.

A way that fails falls through to the next, with the failure in the event log. A copy that does
not finish within `workloads.copy_timeout_s` (at most half the preparing window) gives its host up
instead: a copy the provider may still be running is never raced by a fetch into the same place. Which way to
try is per workload (`workloads.model_sources`, default `[sibling, hub]`). Keeping models between
hosts on a provider's volume is not in this core ([lite/extension-points.md](../lite/extension-points.md)).

## 7. Lifecycle

| Command | |
|---|---|
| `gpm workload list` / `show <name>` | State, hosts, borrowing, spend against the cap, p95 against the target, hours left |
| `gpm workload extend <name> [--hours N] [--max-spend M] --confirm <the raised value>` | A raise of the lease, typed twice as D49 requires; the hold on every host follows |
| `gpm workload end <name>` | Closes the lease: hosts drain (`teardown.drain_timeout_s`) and are destroyed; the key is refused from now |
| `gpm workload rotate-key <name>` | §3 |

The lease expiring is the same as `end`. A supervisor restart adopts a workload's hosts from the
host table as it adopts any rented host (D50); what each belongs to is in its record. **Any
host whose lease is not open** — however it closed: its caps, its time, an operator, a workload
ended, or closed while no supervisor ran — **is released on the next pass**: drained where it is
serving, destroyed where it has nothing in flight. Its spend is recorded under its own lease until
it is gone. An ended workload's keys still identify it, so its app is told `workload_ended`
rather than "unknown key".

**Machines failing alike stop its renting (D313, supervisor §8).** Where two
machines in a row rented for one of its groups were released, never having served, for the same
failure in their agent's or engine's words, nothing more is rented for that group until the
workload is extended, made again, or the pool's configuration applied: its view's
`renting_stopped` gives each such group (`group`, `failures`, `words`, `since`, `resumes_when`,
`said`), and its Now line says it.

## 8. Caps, across workloads

The pool's `max_rented_hosts` and `max_hourly_burn` bound the whole pool, every workload
counted; each workload's lease bounds itself; `workloads.max_open`
bounds how many run at once. The hosts a starting workload has yet to rent are **reserved**: the
shared workload may not take them, nor a workload created later; a workload never waits on one
created after it. Two creations at once are taken one after the other. A workload's lease is
changed only through the workload (`extend`, `end`): the generic lease API refuses it.
A machine rented by one workload is on every other's avoid list (D59). When the pool's caps
leave room for less than a workload's next host, that workload waits and says so; the shared
workload is not starved for a workload, nor a workload for the shared one: the room left is
taken in the order the leases were opened.

## 9. Configuration sketch

```yaml
workloads:
  max_open: 3
  borrow_share: 0.25              # of the shared workload's ready workers, while preparing
  rotation_grace_minutes: 30
  min_reliability: 0.95
  eviction_prior_per_hour: 0.10   # until a machine has a history of its own
  model_sources: [sibling, hub]   # where a new host's models come from, in order (§6)
  best:                           # by workload name: its best model per operation (D350)
    research-run: { chat: gemma4:31b }
```

## 10. What is refused

- A workload without a dollar cap; one naming no profile whose model has no build for
  `rented.engine` (the refusal names the profiles that hold it); one naming a profile that is not
  defined or does not hold every model it names.
- A workload key on the control API, the console, or another workload's path prefix.
- A latency target the pool cannot measure is **accepted** and marked unmeasured — a target
  is a wish until there is a log — but a `--parallel` above `limits.max_rented_hosts ×` the
  card's workers is refused with the arithmetic.
- Borrowing from anything but the shared workload; the shared workload borrowing at all.
- A workload's start that would cross a pool cap.

## 11. Workloads a program creates (D117)

A program holding a **provisioning key** creates its own workloads through the SDK, within a grant
an operator set (`gpm provisioner create`, or the console's Programs section):

```python
from gpm_client import WorkloadProvisioner

with WorkloadProvisioner(url, os.environ["GPM_PROVISIONING_KEY"]) as pool:
    with pool.workload("gemma4:31b", latency_s=20, parallel=16, hours=6, max_spend=25) as w:
        reply = w.client.chat("gemma4:31b", [...])
```

- **Four calls under `/pool/provisioning/`** on the router's listener: `POST requests` (a plan or a
  create), `GET requests/{id}`, `GET workloads/{name}`, `POST workloads/{name}/end`. The router only
  records a request; the supervisor answers it within `provisioning.request_poll_s` (a watcher, not
  a pass), one request per hold of the lock and a few per look, so a pass never waits behind a
  queue of them. The two processes never call each other.
- **One request at a time per key**, and at most 20 a minute (`429`): each may cost a market
  search the whole pool waits on. A create is refused before its search when the pool has no room
  for another workload at all.
- **A profile** (`profile=` on `workload()` and `plan_workload()`, `profile` in the request) is
  named as the operator names one (§2 step 1): it picks the build of its one model, and so the engine
  its machines run (D211). The grant does not list profiles: a profile chooses only which build of
  a model the grant already allows is fetched, and the money is bounded as for any workload — the
  plan sizes and prices the profile's builds (card, disk, cards per copy), the budget is typed and
  within the grant, the lease caps it, and the pool's caps hold. The operator defines the profiles
  and their builds; a program only names one — any
  defined profile, ticked in `rent_profiles` or not, as the operator may (a profile kept for
  workloads alone is one the shared hosts never rent as). Anything but a name of up to 64
  characters is refused before it is looked up, and an unknown name is told only the profiles
  holding the models the request names.
- **The workload's key is made in the program**; only its SHA-256 is sent, and it is the create's
  identity: sent twice — its answer lost — it is one workload, and the SDK sends it again until it
  hears. A hash another key already sent is refused (`409 key_hash_taken`).
- **Bounded twice**: by the key's grant — workloads at once (ending ones count), dollars per
  workload, dollars committed in any 24 hours (the budgets of the workloads it made in that time or
  still has open, not what has been recorded; one that has ended counts what it spent — D125), hours, models, kinds of machine, whether it may borrow, its idle cutoff's maximum,
  an expiry — and by `provisioning.max_spend_per_day` across every key. A budget is always typed.
- **No hosted APIs.** A program's workload never reaches a hosted API: hosted spending is the
  pool's hosted budget alone (§13), which only the operator sets. A hosted burst, a model asked for
  with `parallel: 0`, and a grant naming hosted dollars (`hosted_per_day`, `hosted_per_month`) are
  each refused in words.
- **A host the budget cannot carry is never rented** (D124), and a workload whose budget carries none of
  the offers a round found stops searching until a host leaves or its lease is raised (D126). The rule:
  what the workload's hosts burn, with the new
  one at its price, over the hours its lease has left, must fit the dollars it has left.
- **Hours** stay within what the provider's dead-man timer covers (`max_hours_without_deadman`
  where it has none): a grant, a plan and an extension past it are refused, as for any lease.
- **Idle-end**: a program's workload that is serving and has had no request for its cutoff — 15
  minutes unless the create says otherwise, never above the grant's maximum — is ended. The clock
  starts at the later of its last request and the moment it began serving: a program waiting on a
  slow preparation is not idle. One that dies while its workload prepares is bounded by its lease.
- **No client certificates**: a grant naming `certs`, or a create sending a signing request
  (`csr`), is refused in words rather than ignored — a requirement silently dropped would let the
  workload be reached by its key alone.
- A program's workload key is never rotated by the pool, which never had it; the program creates a
  new workload. Revoking a key stops new workloads at once; revoking it with `--end-workloads`
  (the console's "Revoke and end") also ends the ones it made.

## 12. Several models in one workload (D118)

A workload names one to four models (`workloads.max_models`), each with its own `latency_s` and
`parallel`; hours, budget, kind of machine, borrowing, the idle cutoff, the lease and the key are
the workload's.

```
gpm workload create research --hours 6 --max-spend 25 \
    --model gemma4:31b --latency 20 --parallel 16 \
    --model embed-small --latency 2 --parallel 4
```

`POST /pool/workloads` takes `models: [{model, latency_s, parallel, max_run_s}, …]` in
place of `model`, `latency_s`, `parallel`, `max_run_s`; the SDK takes `models={name: {latency_s,
parallel, max_run_s}}`. `max_run_s` is optional for each model; on the command line `--max-run` is
given once for each `--model`, in the same order, or not at all — `unlimited` for a model with none.

- **Each model's run limit** (§1, D314) is its own: a model of the workload with none runs on while
  another is stopped at its own. The plan says it with each model ("a run ended past 120s"), and
  `workload show` carries it in each model's `targets`.

- **Groups.** A machine holds one model, so a workload's hosts are divided into groups, one per
  model, each host in the group of the model it was bought for. A group is what scales — its own
  floor (its hosts at the start), its load and waiting requests (for its model only), its ceiling
  (its model's answers at once), its reservation and its sibling copies. The lease's `workers` is
  every model's answers at once together. A request carrying `placement` is refused in words.
- **Measuring.** A model's latency curve is built from answers served on its own hosts.
- **Routing.** The key reaches the workload's hosts; the model picks among them. A model outside
  the workload is `404`, naming its models. A model whose group has no ready host yet borrows a
  shared host that serves it, where the workload may borrow, or is refused `503 workload_preparing`
  — even while another group serves.
- **State.** `serving` once every group has a ready host; until then the models without one borrow.
  The idle cutoff (§11) counts from then: a workload whose groups do not all come up is bounded by
  its lease.

## 13. The app's spending policy: steady, and bursts to hosted APIs or rented machines (D165)

A workload may say how it is to be served as its demand rises and falls — the app knows its
pattern; the pool carries it out. Every part is optional, and any mix is allowed.

```python
pool.workload(
    "llama-3.3-70b", latency_s=4, parallel=48, hours=24, max_spend=400,   # steady: 48 at once
    bursts={
        "hosted": {"after_s": 5},
        "rented": {"after_min": 10, "max_hosts": 4, "budget": {"per_day": 60}},
    },
)
```

- **Steady** is the workload's `parallel` at its `latency_s`, as it always was (§2, §5): the pool
  works out the hosts that meet it — two of 24 each, where the card serves 24 within 4 s — and
  keeps them for the lease. There is no separate `steady` field here; one sent is refused in words.
- **`bursts.hosted`**: a request that finds no free worker waits `after_s` (default 5) for one, then
  goes to a hosted API (hosts-routing-capacity §5, tier 30) if **the pool's hosted budget** has
  room. A model no machine serves goes at once. A workload has no hosted budget of its own: the
  pool has one (`pool.bursts.hosted.budget`, in dollars per request, per day and/or per month), and
  every hosted answer — the shared workload's and every workload's — is held against it (D166). A
  `budget` inside a workload's hosted burst is refused as unknown; a hosted burst on a pool with no
  hosted budget is refused, nothing being able to pay for it.
- **`bursts.rented`** — `after_min` (default 10), `max_hosts` (required), `budget` (`per_day`
  and/or `per_month`; `per_request` is refused, a machine being paid by the hour):
  - **When.** Only once every base host is serving and its load — busy workers and requests that
    waited, a request spilled to a hosted API among them — has stayed above them for `after_min`
    minutes, measured from the moment the whole base served and still fell short. Before then,
    more load is the base's to meet. Then the ramp (§5, D66) adds hosts, at most `max_hosts`
    beyond the base for each group of its hosts (one per model, §12).
  - **Burst hosts are not the base.** They never count towards the hosts it keeps: a base host
    lost is rented again at once, beside them. When the load falls they are the surplus, given up
    first, after the scale-down window and idle cutoff; while one is held, what the load wants —
    never less than the base — is what decides surplus.
  - **Paid from the lease**, the only spending authority: its `budget` is a limit inside it. A
    derived budget (§2 step 4) carries the burst — the less of `max_hosts` hosts at the first
    host's price for every hour, and the budget over every UTC day and month the hours touch, shown
    as `rented_burst.in_the_budget` in the plan; a typed one must hold it. D124's rule counts a
    burst host only to what its budget lets it cost, and the base to the lease's end.
  - **Within its budget.** A burst host is rented only where the budget has an hour left of every
    burst host with it — else said once (`workload_burst_bound`) and not searched for again until
    the day, its burst hosts, its policy or its lease change. What burst hosts cost (the ledger's
    running totals, released hosts too) reaching the day's or the month's limit less the safety
    margins a lease's cap is enforced with — each provider's on what was spent there (D318) —
    drains them all (`workload_burst_ended`); the base is
    untouched. A policy that no longer has a rented burst drains them at once. The workload's
    view shows `rented_burst`: spent today and this month, and burst hosts held.
- **A budget spent** stops that kind of burst for the rest of its period — UTC days and months —
  and the request is answered 503 `hosted_budget_spent` where no machine frees in time; the other
  kind, or the queue, takes over. No request is sent beyond a budget (D166). What is left of the
  pool's hosted budget is in `GET /pool/status` (with an app key) under `budgets`.
- **The shared workload** — requests made with the app key alone — takes its hosted burst from
  the configuration's `pool.bursts.hosted` (`after_s`, `budget`, and `reserve_max_tokens`: the
  output a request naming no `max_tokens` is reserved for, default 4096). **Without it, no hosted
  API is reached at all** — by the shared workload or any other.
- **A budget bounds time**: `per_day` or `per_month`, or both; `per_request` is an extra limit on
  one answer, never a budget alone. A hosted burst is refused where no hosted API in the pool
  serves any of the workload's models.
- **A hosted API is the pool's, reached on the pool's hosted budget — never borrowing** (§4): its
  workers are not the shared workload's to lend and do not count in `borrow_share`. A workload
  still starting that may borrow takes a shared machine first; one that may not, or finds none,
  goes to its hosted burst at once, there being no machine of its own to wait for.
- **Who sets it:** its operator — `bursts` in `POST /pool/workloads`,
  `POST /pool/workloads/{name}/policy`, or `gpm workload create|policy <name> --hosted
  [--hosted-after …]` (`--no-hosted` takes it away). A program sets a rented burst only, through
  the SDK with its provisioning key (§11, D117) — `pool.workload(..., bursts={"rented": {...}})`,
  and `w.set_bursts({...})` while it runs (`POST /pool/provisioning/workloads/{name}/policy`, a
  request the supervisor answers like a create); a hosted burst from a program is refused (§11). A
  change takes effect at the router's next look at the workload table; what was spent today and
  this month still counts.
- **Changed while it runs**: the policy sent replaces the one it had (the command line keeps a
  burst its flags do not name: `gpm workload policy <name> --rent-max-hosts 2 --rent-per-day 30
  [--rent-per-month …] [--rent-after …]`, `--no-rented`). A rented burst draws on what the lease
  has left; more money is the lease's to give (`gpm workload extend`, typed twice, D49).
- **Served by hosted APIs alone: `parallel` 0.** A model asked for with `parallel: 0` (and no
  `latency_s`, which would say nothing) gets no machine: none is planned, rented or borrowed for
  it — not even while its workload prepares and may borrow — and its requests go to the pool's
  hosted APIs from the first, paid from the pool's hosted budget. It needs a hosted burst, and a
  hosted API serving it; the burst cannot then be taken away while it runs. Its waiting is no
  machine's to meet: it never counts towards a group's load.
- **A workload whose every model is so rents nothing**: no market search, no hosts, no
  `max_spend` (refused) — what it spends is held against the pool's hosted budget. Only the
  operator makes one: a program's `parallel: 0` is refused (§11). Its lease cannot rent and carries only its hours; it serves
  from creation; its hours end it though no fleet looks at a lease that rents nothing (a pool
  without rented capacity may make one). A rented burst is refused for it.
- **Mixed**: machine-run models are planned, grouped and rented as §12 says; the plan names the
  others in `hosted_alone`.

**A hosted-only model** (D165) — one whose catalog lists hosted builds only, as for Claude or GPT,
which no machine can run — goes to hosted APIs from the first request. The pool never rents,
prepares or plans a machine for it; a workload asks for it with `parallel: 0` and a hosted burst,
and `parallel` above 0 for it is refused, saying the model has no build a machine runs. A hosted
API holds only builds named for its engine (`engine: openai-api`, priced): a build naming no
engine is a machine's. A workload of several
models (§12) may mix machine-run and hosted-only models: each follows the part of the policy that
can serve it.

| The app says | What happens |
|---|---|
| `steady` + `hosted` + `rented` | base on machines; short bursts to tokens; long bursts rent |
| `steady` + `hosted` | every burst to tokens; nothing rented |
| `steady` + `rented` | bursts wait for rented machines, as before; no tokens |
| `hosted` alone (`parallel` 0) | everything to hosted APIs; no machine |
| `steady` alone | the base, then the queue |

## 14. The route an answer took

- **The route.** Every answer from a host carries `X-GPM-Route` (the SDK's `reply.route`): a
  workload's own machine is `steady/rented`, or `when_full/rented` where it was rented for a burst
  (the supervisor publishes which hosts were, `hosts.burst`); a shared machine it borrows while
  it prepares is `until_ready/shared`; a hosted API is `until_ready/hosted` while the workload has
  no ready host of its own for the model, else `when_full/hosted`. A request on the app key alone
  is `steady/shared` on the shared workload's machines and `when_full/hosted` on the pool's hosted
  burst.
- **Logging and stats.** The request log keeps `route`; `GET /pool/stats` takes `by=route`, from
  an hourly table of its own (`stats_routes_hourly`, by workload, app, model and kind; a host or
  provider filter with it is refused, `400`).
