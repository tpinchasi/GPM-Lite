# Specification — Hosts, Capacity, Model Resolution and Routing

> Reasons for each rule are in [../decisions.md](../decisions.md) (D2, D4–D6, D9, D13, D22, D23).

## 1. Hosts

### 1.1 Host record

| Field | Meaning |
|---|---|
| `host_id` | Stable name within the pool |
| `kind` | `local` / `fixed-remote` / `rented-interruptible` / `rented-on-demand` |
| `provider_ref` | The provider's own identifiers, for rented hosts (instance, machine, offer) |
| `transport` | How it is reached: `tunnel`, `http` or `https` (§1.3), and the resulting URL and auth headers the router dials |
| `capabilities` | What the host can run — a set of labels such as `apple-silicon`, `cuda`, `fp8` — and how each was learned (§4.2) |
| `variants` | Per logical model: which build this host serves, its runtime class, whether it enforces structured-output schemas |
| `priority` | Routing tier; lower is used first. Defaults by kind: `local` 0, `fixed-remote` 10, `rented-interruptible` 20. Overridable per host |
| `workers` | The host's workers and their states (§2) |
| `state` | §1.4 |
| `cost` | Hourly rate, estimated spend, provider-reported spend, the lease it is charged to |
| `measured` | Rolling throughput, latency, failure and corrupt-output counts |

### 1.2 Kinds

| | `local` | `fixed-remote` | `rented-interruptible` |
|---|---|---|---|
| Exists because | it is configured | it is configured | a lease needed capacity, or an operator prepared it |
| Pool creates / destroys it | no | no (optional start / stop / restart commands) | yes |
| Pool configures its engine | no — verified, not set | no — verified, not set | yes, at creation |
| Can disappear without notice | rarely | rarely | yes — outbid at any time |
| Treated as always up for routing | yes, but still probed | no | no |

**Both rented kinds are supported** (D52), chosen by `rented.mode`: `interruptible` bids and
can be outbid; `on_demand` pays the listed price and cannot be; `cheaper` — the default, where
the file names none (D320) — looks at both and lets ranking decide, so the pool rents whichever
is expected to cost least, within the same caps and ceilings. A fixed price is never bid down
— above a ceiling it is refused, because offering a marketplace less than it asks does not rent
the machine — and a non-interruptible host that stops was not outbid, so it is released rather
than re-bid on. A provider that sells
none of the listings the mode searches for — one declaring no interruptible offers, under
`interruptible` — is not asked, and the market view, the decision log and the plan say so; a
file in which no enabled provider sells them is warned of (D317).

**The mode is a default, not a fence** (D55). It governs what the pool rents by itself — overflow
under a lease, recovery after an eviction. An operator preparing a host may name a `kind`, or
one particular offer from the market view, whatever the mode; so one pool can hold on-demand
hosts and bid hosts together, and each reports which it is (`interruptible`). A chosen offer
goes through every filter, ceiling and cap any other offer does, and if it cannot be rented —
gone, outbid, or no longer passing — nothing is rented instead.

**A hosted model API is a host of kind `hosted`** (D164): OpenAI, Anthropic's OpenAI-compatible
endpoint, Together, Ollama's cloud, or any other that serves the OpenAI-shaped `/v1` paths, reached
with an API key. It is written with the fields every host has: an `https` transport whose
`base_url` is the provider's whole OpenAI base (`…/v1`, or Groq's `…/openai/v1`), and `workers` —
its rate limit, as requests in flight. Its key is typed into the console's Providers screen and
kept in the credential store, bound to that `base_url` (providers.md §10, D171) — or, where the
transport names `bearer_env`, read from that variable instead. Its engine is `openai-api`, the same for every provider; it has no agent, no tunnel and no
`residency`. Nothing is pulled, loaded, rented or released on it; the supervisor asks its
`/v1/models` for health and its models, which spends nothing. Each catalog variant for it names the
provider's name for the model, the kinds it serves there, and its price (§4.1); it holds only such
variants (`engine: openai-api`) — one that names no engine is a machine's, never a provider's.

**A hosted API speaking Anthropic's Messages format is `engine: anthropic-api`** (D169, D170) —
Claude, at `https://api.anthropic.com/v1`, and any provider serving `/v1/messages` the same way. A
provider that speaks both formats is two hosts, one per engine. Claude is reached only so:
Anthropic's OpenAI-compatible layer does not cache at all, and is retired. The pool asks for
Anthropic's 5-minute prompt cache on every request that carries no cache mark of its own — one
top-level `cache_control`, renewed free on each use — unless the host says `cache_prompts: false`;
its builds carry `price.cache_write` (and `cached_input`, a cache read).

```yaml
  - id: anthropic
    kind: hosted
    engine: anthropic-api
    workers: 8
    transport: {type: https, base_url: https://api.anthropic.com/v1, bearer_env: ANTHROPIC_API_KEY}
# catalog: the provider's name for the model, and its prices per million tokens, from its price page
  chat-large:
    variants:
      - {tag: <provider model id>, engine: anthropic-api,
         price: {input: <in>, cached_input: <cache read>, cache_write: <5-minute write>, output: <out>}}
```

**Ollama's cloud is reached only this way** (D168): a host at `https://ollama.com/v1`, priced like
any other. A machine's build, or a model in the set with no catalog entry, naming a `:cloud` or
`-cloud` tag is refused by the configuration — a signed-in Ollama would bill it to its account
with no budget counting it. Every Ollama the pool starts runs with `OLLAMA_NO_CLOUD=1` (the agent's,
and a rented machine's), and from any Ollama — one an owner runs signed in too — a cloud model it
lists is never taken for one on its disk, so no request is routed to it. Where several
providers serve one model, each variant names its provider in `requires` and each hosted host
says which it is in `capabilities` (§4.4).

```yaml
  - id: together
    kind: hosted
    workers: 8
    capabilities: [together]
    transport: {type: https, base_url: https://api.together.ai/v1, bearer_env: TOGETHER_API_KEY}
    models: [llama-3.3-70b]
```

What the router does with a provider's refusal, request by request: **busy** (429, 502, 503, 529;
a 429 whose `status` is `RESOURCE_EXHAUSTED` is busy though it says "quota" and "billing", D223 —
unless its limit is nothing, `limit: 0` or a `QuotaFailure` of `quotaValue` 0: then the request is
tried on another host and that host is not cooled, D229) cools that host until its `retry-after` (5 s where it gives none) and the request waits for it or
takes another worker; **out of money** takes the host out of routing — never retried as busy —
until the operator says its money is back (**Money is back** on the console, `gpm host
funds-restored <id>`, `POST /pool/hosts/{id}/funds-restored`): the router publishes what the
provider said with its counters, the supervisor publishes the operator's word in the host table,
and the router routes to the host again on reading a word newer than the refusal. A refusal after
that takes it out again; a refusal is charged nothing. A router restarted forgets the mark, and
tries the provider once more. Anything else is the request's own, returned to the app as the
provider said it and charged nothing.

### 1.3 Transports

Transport is a property of the host, independent of its kind. The router only ever sees a URL
and optional headers.

| Transport | How the router reaches the engine | Auth | Typical use |
|---|---|---|---|
| `tunnel` | A supervised SSH local forward on a local port fixed for the host's life, re-resolved from the provider on every reconnect — kept by the supervisor, or, with `forwarder.enabled`, by `gpm forwarder`, which outlives it (D110) | SSH key | Default for rented hosts; the engine is never exposed |
| `http` | Direct URL | Optional bearer / basic header | Private network or VPN |
| `https` | Direct URL, TLS verified by default; private CA file and client certificate supported | Bearer / basic header, or mutual TLS | An engine behind a reverse proxy |

- Inference engines generally have no authentication of their own. A plain-`http` host on a
  public address with no auth header is **refused at configuration load** unless that host sets
  `allow_insecure: true` — a visible, deliberate choice, never an accident.
- Secrets are referenced by environment variable or file path, never written in pool
  configuration, and never sent to a browser.
- Failures are classified identically across transports, so host states do not depend on which
  is used. For `tunnel`, "tunnel down" and "host gone" are told apart by asking the provider.
- For `tunnel`, a host's SSH key is recorded on first connection and checked on every later one,
  in a known-hosts file the pool owns; the address always comes from the provider's
  authenticated API, never from the host itself. The forward is the `ssh` client run and
  supervised as a child process, reconnecting with back-off on a local port that is fixed for
  the host's lifetime, and it binds loopback only. The back-off is forgiven only once a forward
  has held for 30 s (D60): one that comes up and dies at once would otherwise reconnect every
  second, and a provider answers that by throttling authentication.
- For rented hosts on `http` / `https`, the start-up script must put an authenticating proxy in
  front of the engine. `tunnel` needs none of that, which is why it is the default.

### 1.4 Host states

```mermaid
stateDiagram-v2
    [*] --> requested: lease overflow, or operator "prepare"
    requested --> scheduling: bid placed
    scheduling --> released: bid lost
    scheduling --> preparing: instance running
    preparing --> ready: its model servable — loaded (pinned) or on disk (on-demand)
    ready --> unreachable: probe fails N times
    unreachable --> ready: probe recovers
    unreachable --> recovering: provider reports outbid / stopped
    recovering --> preparing: back on the same machine, disk kept
    recovering --> released: replaced by another host
    ready --> quarantined: corrupt output, or a resident model evicted (pinned hosts)
    quarantined --> preparing: engine restarted, set reloaded
    quarantined --> released: did not clear
    ready --> draining: idle, overflow gone, lease ended, operator
    draining --> released: destroy
    ready --> disabled: operator
    disabled --> ready: operator
    released --> [*]
```

`local` and `fixed-remote` hosts move only among `ready`, `unreachable`, `quarantined`,
`draining` and `disabled`. Only `ready` hosts receive requests, and each request only where its
model can be served (§3, D277).

**`disabled` — out of service — gives the machine's memory back** (D306). Routing to it stops at once; the
requests already on it finish. Once the router can send it nothing more and none is on it, its agent
unloads every model it holds for the pool and keeps each on disk, and keeps its engine from loading
one until the host returns — through an agent restart too. An operator returning it gets its pinned
models loaded again and its engine started at once, whatever had stopped it. A host with no agent,
or one whose agent does not manage its models, keeps what it holds, and says so
([supervisor.md](supervisor.md) §3.3).

## 2. Workers

A **worker** belongs to one host and serves one request at a time. It is a first-class object —
`<host>/w3` — with a state (`idle`, `busy`, `draining`, `disabled`), the request it is serving,
and its own counters.

- **Dispatch is a pull.** A request goes to an idle worker on the highest-priority eligible tier
  (§5). If none is idle it queues, and the next worker to free up takes the oldest request it is
  eligible for. Priority and queueing are one mechanism.
- **Resizing is graceful.** Reducing a host's worker count marks the surplus `draining`; they
  finish their current request and stop.
- **Every worker is visible** in the console with what it is doing.

*(A pool worker is serving capacity on a host. It is unrelated to any "worker" processes an app
may run for its own concurrency, and distinct from the engine's internal parallel slots, which
are the mechanism a worker maps onto.)*

### 2.1 How many workers a host has

The count is the smallest of three numbers — the hardware class's ceiling is an upper bound,
not a target:

```
workers(host) = min( capacity profile maximum   — what this hardware class can usefully run
                   , memory ceiling             — what fits, for the pool's model set and context
                   , operator override )        — an explicit lower number, if any
```

1. **Capacity profile** — a table matched on what the host reports (chip, or accelerator name
   and memory). First match wins; a host may name a profile outright. *Illustrative:* a
   laptop-class Apple-silicon machine → up to 3; an ~80 GB datacentre card → up to 6.
   A profile matches **either** way (D88):
   - `match.hardware` — the market's whole string, e.g. `"2x RTX PRO 6000 WS"`, compared whole
     and case-insensitively. `max_workers` is that machine's total.
   - `match.gpu` — the **card**, e.g. `"RTX PRO 6000 WS"`, whatever the machine holds of it.
     `max_workers` is then **per card**, multiplied by how many there are and held at 64 per
     host: two cards run twice the work, and a second card left idle is what its price was not
     paid for. Naming a card in `hardware` matches nothing, silently — which is why `gpu`
     exists.
2. **Memory ceiling** — engines typically reserve worst-case context memory for every parallel
   slot and evict a model when the *predicted* total exceeds memory, regardless of actual use.
   The ceiling therefore depends on the model set and context length, not only the card:

   `ceiling = (usable memory − fixed overhead) / (memory per worker at the pool's context length)`

   operated at a fraction below the ceiling (default two-thirds), because beyond a knee extra
   concurrency adds latency without throughput. The constants are **calibration entries keyed by
   model set**, since they are only valid for the set they were measured on.
3. **No profile and no calibration → 1 worker**, flagged in the console. The pool does not guess
   upward.

**Built for hosts the pool rents (D45).** A profile matches on the *offer* — its hardware as the
market lists it, compared whole (so two of a card is not one of it), its memory, the rented
capabilities — and is decided **before the bid**, so the engine is launched with that
parallelism and the number is real. The number is then stored with the host and survives a
supervisor restart; editing the profiles later does not reach a host already running. It changes
only when an operator resizes that host (§2.3). With no match, a rented host runs `rented.workers`
**per card** — times the cards the offer lists, held at 64, like a profile that names the card
(D107) — marked as the default wherever it is shown. The market preview shows what each offer
would run. For vLLM the launcher runs a copy of every model on each card, so the number is real
for every model. **For Ollama too** (D190, D329): a machine with more than one NVIDIA card,
or more than one AMD card of one product, runs an Ollama server on each card behind the agent's
router, each given its share of the host's workers, where the models it holds fit one card (D191 —
on a rented host, as the pool judges from every model's known size and the cards its agent counts
for the host's platform); where they do not, or AMD's cards are of more than one product — a
processor's own graphics among them — one server spans every card, as Ollama always ran.

Worker counts are recomputed when the pool's model set or context length changes — never per
request.

### 2.2 Keeping the engine in step

A worker is only real if the engine can run that many requests at once.

- **Hosts the pool creates**: engine parallelism and context length are set at creation to match,
  and stay in step afterwards — a resize relaunches the engine rather than changing the count
  alone (§2.3). Every restart of such a host's engine the pool asks for — the start once its
  weights are on disk, a resize, Ollama's start per card — carries the pool's
  `rented.context_length`, the length it was created with: the agent writes the engine's numbers
  afresh, and an engine given no length starts at the model's own, which on a long-context model
  needs more cache than the card has.
- **Hosts the pool does not create**: the pool cannot set engine parallelism and engines often do
  not report it. Left at a lower default, extra requests silently queue *inside the engine* and
  every latency figure lies. So **test connection** includes a concurrency check — *n* short
  generations at once, wall time compared with one; near *n*× means the engine is serialising —
  and tells the operator what to set.
- **Step down on evidence, never up.** If a resident model is seen evicted, or latency climbs
  with concurrency while throughput stays flat, the supervisor removes one worker and logs why.
  Raising a ceiling is an operator decision. *(Evidence-based step-down and calibration runs are
  post-v1; v1 uses profiles, the formula and overrides.)*

### 2.3 Resizing a host that is already running (D56)

An operator may change a rented host's worker count without replacing the host. The two
directions are not symmetric, because only one of them needs the engine to change:

- **Lowering** takes effect immediately. The surplus workers go `draining`, finish what they are
  serving and stop (§2). The engine keeps its larger parallelism; the pool simply stops using it.
  Nothing in flight is disturbed. This is also how an operator steers traffic away from a host
  that is serving badly without giving it up.
- **Raising** relaunches the engine, because parallelism is fixed when the engine starts. The
  host drains first, so no request in flight is failed; the engine is relaunched with the new
  numbers; the pinned model set is loaded again from the host's own disk — no download — and the
  host returns to `ready`. It is out of service for roughly a minute — longer for a large model —
  reported as a stage like any other preparation.

  The relaunch is made once the host's agent has run its restart with the new numbers, whether or
  not the engine answers by the time the agent stops waiting for it (`restart_timeout_s`, which
  may be shorter than a large model's load). From then the host runs the new count: it is stored
  as what the engine was launched for, the host goes `preparing` — its clock to be ready starting at the
  relaunch — and the readiness probe returns it to `ready` at the new count once the engine holds
  its model set again, or it is given up at `max_preparing_minutes` like any host that does not
  get ready. Its lease's caps apply throughout. A relaunch **not** made — the agent refusing or
  busy, unreachable, the pool's wait for its answer running out, or the restart failing on the
  machine — changes nothing: the host keeps its count and what its engine was launched for, and
  the operator is told why.

What reaches the host is a closed set of bounded whole numbers — `workers`, `models_held`, and
`context` (the pool's `rented.context_length`, §3.1) — exactly as for a delegated host (D41). The relaunch is performed by the
start-up script the pool installed when it created the host; the pool never sends a command, a
path or a URL. The operator asks with `gpm host resize <id> --workers N`; a **raise** relaunches
that host's engine, so the host id is typed again, and the host holds its model set once more
before anything is routed to it. A host with no agent can be lowered but not raised, and says so.

The new number is bounded by the memory ceiling of §2.1 and stored with the host, so an
adoption after a supervisor restart restores what the engine was actually started with. It is an
operator's act and never the supervisor's own pass: a relaunch stops a host serving, and
evidence-based resizing stays post-v1 (§2.2).

### 2.4 Automatic adjustment (D67, D68, D75)

Opt-in: `rented.workers_auto`. A host **starts** at its capacity profile's number — **six where no
profile matches** — and finds its own from there, in both directions.

The engine is launched at the most the machine can really hold: the memory ceiling of §2.1, or
`workers_auto.max` (default 16) where that is lower. The pool uses that many workers or fewer, so
workers stay real — they never exceed what the engine runs — and every adjustment is a change of
router slots: instant, graceful, no restart.

A host that is far worse value than the rest is **given up rather than shrunk** (D75). Its cost per
unit of work is its hourly price all-in over the tokens a second it serves *while serving* — the
tokens of the model it served most in the window, over the time it had one of those answers in
hand, counting only answers that generated tokens and did not fail — so a host the router simply
sent less work, or one ready only late in the window, is not taken for a slow one. It is compared
with the **median of the other ready hosts serving the same model for the same demand**: a larger
model is slower everywhere, a workload sending long prompts for short answers serves fewer tokens
on any machine, and a dear market has no bad host, only dear ones. A host is judged only once its
worker count has stood unchanged, and it has been ready, for `replace_after_s`: one still being
raised runs fewer answers at once and serves fewer tokens a second for that alone — until then it
is a yardstick for the others, not a candidate.

Where a host stays worse than `replace_above_factor` (3×) of that median for `replace_after_s`
(600 s), judged on `replace_min_requests` (20) answers or more, it is drained and its machine
avoided for the rest of its lease's hours — remembered across a restart, from the event log; not
where the provider's id names a class of machine rather than one, which would bar the good hosts
of that class too. The ordinary allocation path rents a replacement *when the demand needs one*:
if the hosts left carry the load, none is rented. Bounds: one at a time — none while another is
draining or a host of its demand is coming up, and none on a lease until a host on it has become
ready since the last; at most two on one lease; never the last ready host of its demand; never
without a lease open for renting whose budget left (after the cap's margin) and hours cover the
replacement's download and the time it takes to become ready. On while `workers_auto` is
(`workers_auto.replace_bad_value`, default on); each host given up is said in the event feed as
`replaced_for_value`, with its ratio.

A host steps **up** by one when it is saturated, requests are waiting, and its last step up raised
throughput by `min_gain`. It steps **down** by one when throughput stayed flat after its last step
up, when a resident model was evicted, or when its service time is far above the pool's median
for the same model. One change per host per window; never above the launch bound, never below
one. A profile's number is therefore a starting point and the evidence for it, not a cap; an
operator who wants a hard limit sets `workers_auto.max`. What a host settles on is kept in the
machine history, so that machine's next rental starts from evidence. This replaces §2.2's "never
up" for pools that enable it.

**What it measures**, all of it written by the router on the request path's edges: the tokens the
engine reports it generated, per host and per window; the host's median service time for the model
it served most, against *the pool's* median for that same model — a pool where everything is slow
has no slow host, only slower hardware; whether a model the pool requires was seen to leave
memory; and whether requests are waiting anywhere, since raising a host nobody queues for buys
nothing. A host already at one worker that still struggles is not lowered further: that it may
not be worth keeping is the tear-down's decision, not this one.

## 3. The pool's model set

A pool declares **the set of models it serves**, and **a machine holds one model of it** (D89):
the one its `models:` names on a configured host (at most one entry; naming more is refused at
load), or, absent, the first model in the set it can serve. A host holds one build of that model —
its first usable variant — permanently, and nothing is ever swapped out. The set is whole across
the pool, not on every machine: a host per model. A hosted API (`kind: hosted`) is not a machine
and may serve several models.

`rented.models` is the set the pool may rent machines **for** (absent: any model the pool needs),
and each machine it buys is given **one** of them — whichever model has the fewest hosts serving
it, ties going to the order the operator listed them (D94). A host is prepared only for what it
was bought for, and **ready when it holds that** (D97).

Which model a new rented host is bought for (D95): a model **no host serves at all** first —
availability before capacity, since no throughput elsewhere makes up for a model that cannot be
served — then, among covered models, the one whose requests are queueing most. A host that is
the only one serving its model is **never torn down** — except where that model is one no
machine of the operator's in service holds: such a host goes once unused, and the model's next request
rents a machine back (D315, [supervisor.md](supervisor.md) §5.2).

The pool **refuses at load** any configuration where some model in its set would
be held by no host — the only other symptom would be a 503 for that one model, long after the pool
looked healthy, with nothing saying why. A disabled host covers nothing.

### 3.1 Model profiles (D111)

What a rented machine holds is said with **model profiles**: each names **one model**, with
the build a machine fetches for it; a profile naming more is refused (a rented machine holds one
model: make a profile for each of them).

```yaml
rented:
  model_profiles:
    chat:      { gemma4:26b: nvidia/Gemma-4-26B-A4B-NVFP4 }
    chat-fp8:  { gemma4:26b: RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic }
    small:     { gemma4:e4b: google/gemma-4-E4B-it }
    embed:     { nomic-embed-text:latest: nomic-ai/nomic-embed-text-v2-moe }
  rent_profiles: [chat, small, embed]   # what the pool may rent hosts as, in preference order
  split_across_cards: { chat-fp8: 2 }   # cards each copy spans (D114); unnamed profiles: 1
  profile_accelerators: { small: [rocm] }   # the platforms a profile's machines are searched on; unnamed: the pool's
  profile_images:                       # a profile's own image, pinned by digest; unnamed: its engine's
    big-moe: { image: "vllm/vllm-openai:custom-moe@sha256:<64 hex>", capabilities: [] }
  profile_engine_options: { big-moe: [expert_parallel] }   # beside engine_options, for its machines alone
```

- **Each machine is bought as exactly one profile**, and holds exactly its build. Which one: a
  profile holding a model no host serves first (in the order profiles are listed), then the
  profile whose model's requests are waiting most, then the one with the fewest hosts. The same model may have a
  different build in different profiles. A host on its way counts as serving its model; where the
  shared lease rents one machine at a time, a profile with a machine on its way is passed over while
  another has none (unless requests wait only for profiles with one on its way), so machines of
  different profiles come up side by side (D213, supervisor.md §5). A machine rented for a model
  asked for that only a rented machine serves is bought as the first profile holding that model,
  in the order listed, that a machine can be rented as (D315, supervisor.md §5.2).
- **What a profile holds sets the least card and disk searched for** (supervisor.md §6.1).
- **A profile may be split across cards** (D114): `split_across_cards` gives it N — 1, 2, 4 or 8 —
  and a machine bought as it runs one copy of its model per group of N cards, the model split
  across the group by the engine (vLLM's tensor parallelism), each card holding 1/N of it.
  This is how a model larger than any one card is served. The search asks for whole groups of N
  and the card a 1/N share needs. Refused at load for an engine that cannot split a model on
  request, and beside an operator's own `engine_start`.
- The file refuses: a rented profile that is not defined; a profile holding a model outside the
  set; a build the catalog does not list for that model, or one its profile's engine cannot run; naming
  `rented.models` beside `rent_profiles`; and a model in the set held by no configured host and
  no rented profile.
- **A profile may list its model alone** (D211): `chat: [gemma4]`, where the model has exactly one
  build a rented machine can run (a build naming no engine counts; a hosted API's, or one for an
  engine whose server a machine's own agent starts (D148), does not). The file
  is read as if the model's build were written. A model with several such builds needs the build
  said, and listing it alone is refused with the builds to choose from; one with none is refused.
  Both forms may sit in one file.
- **A profile's engine is its builds'** (D211): the one engine its builds name. A build naming no
  engine is any machine engine's and goes with the others; a profile none of whose builds names one
  runs `rented.engine`. Where renting is set up (D172), a profile whose builds name two engines is
  refused — a machine runs one engine — as is one whose engine no rented machine runs (a hosted
  API, `auto`, an engine started by a machine's own agent). While renting is not set up, the file
  is read as before, by `rented.engine` alone. Machines of an
  engine other than `rented.engine` start as `rented.engine_setup.<engine>` says (`image`, `images`,
  `engine_start`, `engine_options`, `engine_port`, each as its top-level namesake), or with that
  engine's defaults where it has no entry; the top-level fields are `rented.engine`'s setup, so
  naming `rented.engine` under `engine_setup` too is refused, as are `auto`, a hosted API and an engine
  not installed. Each engine's setup is held
  to that engine as `rented.engine`'s is: its options, its images' words, its start's words, what its
  builds need of the image.
- **Profiles on several engines are rented side by side** (D211). Each machine is searched for,
  imaged, started and recorded with its profile's engine: the card and disk its builds need, its
  engine's image and least driver, that engine's
  start, options and port, and the agent and weights its engine needs. What a host runs is kept in
  its record (`engine`, `engine_port`, D93), so a restarted supervisor, a restart, and the router's
  host table follow the machine, not what the pool buys now. A workload group's machine runs the
  engine its builds name the same way; a workload without a profile is given `rented.engine`'s
  builds, and rents that engine's machines. Where the pool rents by
  profile, the router counts a rented machine as a possible holder of a model only as some defined
  profile names it (a workload may name any), or as a workload without a profile would rent it —
  the build a workload's own rule chooses (`rented.engine`'s first build of the model that engine
  serves, from an image listed as carrying what it needs) — matched by model and build.
- **A profile may have its own accelerator platforms** (D328): `profile_accelerators`
  gives it a list of `cuda` and `rocm`, which narrows the platforms the shared lease's machines of
  it are searched for on beside `rented.capabilities` and the search in force's `accelerators`
  (supervisor.md §6.1) — so one profile's machines may be AMD's while another's are NVIDIA's. A
  platform one of its builds' `requires` rules out is left out for it. The file refuses a list
  for a profile not defined, an empty one, one that leaves the profile no platform its builds run
  on, one that leaves none together with the pool's list, and lists that leave it only platforms
  one of its builds' `requires` rules out. The console's profile save keeps each profile's list,
  and drops a removed or renamed profile's. A workload renting as the profile is searched for on
  the platform its plan priced, not by this list.
- **A profile may have its own image and engine options** (D366): `profile_images`
  gives the machines of it — the shared lease's, and a workload's created naming it
  (D369) — one image, pinned by digest (`repo:tag@sha256:…` or
  `repo@sha256:…`), with optional `capabilities` — for a model whose architecture the engine's
  tracked release does not load yet; every other profile keeps its engine's image, the tracked
  release still tracked. `profile_engine_options` gives its machines named options of the engine's
  start besides `engine_options`, from the engine's closed list (vLLM's `expert_parallel`). The file
  refuses either for a profile not defined; an image not named by digest, one whose profile's builds need of it what it does not say it
  carries (D146), and one for a profile searched for first on a platform whose image the engine
  names apart (it says no platform, D309); an option the engine does not offer, an empty or repeated
  list, and options beside the engine's `engine_start`. The profile's image is the operator's word:
  it is never checked against its builds' architectures (plugin-interfaces.md §"Choosing the build
  per machine"); where the engine's own image would now load them, the pool says once that it may
  be removed, and never removes it. The console's Profiles tab shows both, and its save keeps them
  for the profiles still there, dropping a removed or renamed profile's. A workload's machines start
  from their engine's image and options.
- **Every build of a profile is one its engine fetches as written** (D211): its engine's own tag rule where it states one, a repository `owner/name` for an
  engine that builds from the hub, anything for Ollama. Where renting is set up, a profile holding
  a build its engine cannot fetch — `gemma4:31b` in a vLLM pool's profile — is refused, naming the
  profile, the build and what the engine expects; a profile holding a build no rented machine runs (a hosted API's)
  is refused saying so.
- With `rent_profiles` empty the pool rents as it did before profiles: `rented.models` decides,
  a machine for one of its models.

What a rented host was bought as — its models, profile, builds, cards per copy and disk — is kept in the host
table, so a restarted supervisor asks it for exactly what it holds.

How a host holds what it was given is its **residency** policy, set per host:

| `residency` | A model is servable when | A model found evicted | For |
|---|---|---|---|
| `pinned` (default) | Each model is **loaded**, in one engine process, kept indefinitely — or on disk while its agent loads it, where the engine loads on first use (D283) | Takes that model out of routing, the event logged; the host leaves `ready` only when it can serve none of its models (D277). Where the engine loads on first use and the agent reports it held pinned, it stays routed while the agent loads it again, and a request that finds it cold pays the load (D283) | A machine dedicated to serving: nothing is swapped while its pinned models fit together |
| `on_demand` | Each model is **on disk**; the engine loads a model on first use and may evict it when memory is wanted elsewhere | Nothing: the next request for it pays the load again | A machine also used for other work — a laptop — where keeping tens of gigabytes resident is not acceptable |

Hosts the pool creates are always `pinned`: it configures them, so it sets this at creation.
On the others the policy is verified by test-connection and every probe.

**A model may say its own residency (D272).** A host's `models` entry is a model's name or
`{name, residency}`; a model whose entry says none is held as the host's `residency` says, so a
plain name reads as it always did:

```yaml
- id: mac-ollama
  residency: on_demand          # the default
  models:
    - name: chat                # pinned: loaded and kept
      residency: pinned
```

Each build is then held, verified and routed by its own residency: a request is routed to the host
for a pinned build only while that build is loaded, for an on-demand one while it is on disk; and the agent loads
and pins the pinned builds and leaves the others to the engine. A pinned build on disk that its agent
is still loading — just pinned, or released by the engine and being loaded again — is routed meanwhile
as an on-demand one, where the host's engine loads a model on first use (Ollama;
not vLLM or whisper.cpp), and its agent's report lists the build held pinned, with
no failure (D283): the request that finds it cold pays the load, and the agent is still told to pin it. The host
table publishes, beside the host's `residency`, the builds routed otherwise (`model_residency`, by tag:
held otherwise, or pinned and being loaded), which the router reads. An
engine that cannot load a model on first use (whisper.cpp — D148) takes no model
on demand, as it takes no host on demand. A host that names no model holds its one model as its
`residency` says.

**A model may say its longest run on the host (D321).** An entry may also say `max_run_s` — seconds
above 0 and at most 604,800, or `unlimited` — `{name, residency, max_run_s}`, each but the name
optional. On that host, for that model, it wins over the model's own run limit (its workload's
`max_run_s`; `pool.max_run_s` for the shared one, D314): a run there past it is ended as D314 ends
one, a stream's included, and the router waits that long for the model's whole
answer there (§5 rule 7). `unlimited` lifts the model's limit on that host and leaves the wait to what is learned. A
model leaving the host's list takes its entry with it; the console's and the control API's edits of
a machine's model keep what its entry says, and `gpm config plan` says a change of it:

```yaml
- id: mac-ollama
  models:
    - name: big-chat
      max_run_s: 3600           # one run of it here may take an hour, whatever the pool's file says
```

On a machine running **one Ollama server per card** (D190, D192), what the pool reads — loaded, on
disk, healthy — is the router's answer for the machine: a model is loaded only once **every** server
holds it, and the host answers only while every server does. Under `pinned` the agent pins each
model on every server; under `on_demand` each server loads and unloads by itself.

- The model set belongs to the pool, with its hosts, key and budget. **Leases do not name models.**
- **A model a host cannot hold is not routed to it** — not loaded where it is pinned (unless its
  agent is loading it, on an engine that loads on first use — D283), not on disk where it is on demand. A host is asked for its one model.
  **A machine of the operator's own is `ready` while its model can be served** (D277); one still
  downloading, loading or failed is said per model — `models_not_ready` in the host's status, a
  line under its state in the console, an event `model_not_servable` when it drops out and
  `model_servable` when it is back — while the host's `last_error` stays clear. A host that cannot
  serve its model stays `preparing`. **A host the pool rents** joins on what it was bought for (it
  is delivered, and paid for, as that — supervisor §8). The
  pool's capacity — measured against a lease's demand, and read before a rented host is torn down as
  surplus — counts a configured host only while it serves its model. The console says which
  host fails and by how much. The set, the context length and the smallest host have to agree.
- **A request for a model outside the set is refused** (`404 model_not_in_pool`), never loaded.
  Adding a model is a configuration change: the hosts given it fetch it, and serve it once it is ready.
- **Nothing is ever downloaded because a request asked**, on either policy. A tag that is not
  on disk keeps that model out of routing on the host until the operator pulls it. A load into memory on an
  on-demand host is the engine's own behaviour, for a tag the operator listed and put there;
  the request that finds a model cold pays its load time, and `X-GPM-Wait-S` does not include
  it — that is generation from the pool's point of view.

**In the console's Profiles tab**, each build shows what it does — chat, chat that sees pictures,
chat on text only, speech to text, ranking, embeddings only — and the operator can change it; a
build found on the hub starts from the hub's task (`automatic-speech-recognition` is speech to
text, `text-ranking` ranking, `image-text-to-text` pictures; `text-classification` says nothing).
A build whose kind the rented engine cannot serve — Whisper on Ollama hosts — says so beside it,
and saving is refused by the configuration's own check (D147). Each vLLM image has a *decodes
audio* box (`audio-decoding`), and a profile holding speech with no image ticked says so.

### 3.2 The best model per operation and language (D350, D351, D362)

The operator may name, for each operation, the model an app should use — **advice, never a
substitution**: a request still names its model, and the router serves the one it names.

```yaml
pool:
  model_set: [big-chat, chat-model, ranker-en, listener, listener-he]
  best:                                  # the shared workload's: app keys read it
    chat: [big-chat, chat-model]         # the first ready one: the big one while its machine serves
    rerank: ranker-en                    # its build says `languages: [en]`
    transcribe: { he: listener-he, default: listener }
workloads:
  best:                                  # by workload name: that workload's key reads it
    research: { chat: research-chat }
```

- **The operations** are the kinds a build may serve (`serves`, §4.4): `chat`, `embed`,
  `transcribe`, `rerank`, and any added there.
  Each names a model's name — the same for every language — or a table by language: ISO 639-1
  codes, lower case (`he`, `en`, `ar`, …), and `default` for every language without its own.
  A table without `default` serves only the languages it names.
- **An ordered list** may stand wherever a name does, in a table by language too
  (`{default: [a, b], he: [c, b]}`): **its first ready model is the answer** — ready as a model's
  `ready` in the status says (a ready machine or hosted API the key may use holds it now). Where
  none of the list is ready, **the first is the answer**, so a request for it still wakes a machine
  or rents one by the pool's own rules (a lease, its caps). A list names each model once.
- **Checked when the file loads**, each entry refused with its place, model, operation and
  workload named: an operation that is not a kind; a language that is not an ISO 639-1 code; for
  `pool.best`, a model not in `model_set`; for `workloads.best`, a model neither in the set nor a
  `workloads_only` entry, or a name that is not a workload's; a model none of whose builds this
  pool could hold serves the operation; a model named for a language its builds do not take,
  where every build says which it takes (`languages`, §4.1); and a model named twice in one list.
  Every model of a list is checked.
- **A workload's own entry** replaces the pool's whole entry for each operation it names — every
  language with it; an operation it does not name keeps the pool's, where the workload serves that
  model. Its models are known only once it exists, so **creating a workload whose name has an entry
  naming a model it would not serve is refused** — any model of a list — naming the model, the
  operation and the workload. A best model the key cannot use (the file changed under a running workload) is left
  out of what its key is told.
- **A model leaving the shared set** through the console takes its `pool.best` entries, and the
  `workloads.best` entries naming it, with it in the same write, as its run limit (D314); a
  workloads-only model never was in the set, and keeps its.
- **What a key is told** (app contract §3): of each list, the model that is the answer now.
  `GET /pool/status`'s `models` gives it `best_for: {operation: [language or "default"]}`, and `best` says per operation which languages have a model of their own and whether a default does: what
  each takes, whether it is ready and its place in the list, never its name.

## 4. Model resolution

### 4.1 Logical names and the catalog

An app asks for a model by its **logical name**; the pool serves the build that suits the host.
**Only names listed in the catalog are ever resolved.** Anything else is passed through exactly
as requested: no substitution, no guessed names, no pull. (A convention that downloads
artifacts by a guessed name is a supply-chain risk, a silent substitution nobody wrote down,
and an unrequested multi-gigabyte download.)

A catalog entry lists variants in preference order. Each variant states the **host capabilities
it requires**, its runtime class, and whether it enforces structured-output schemas:

```yaml
models:
  my-model:7b:
    variants:                                   # first variant whose requirements the host meets wins
      - tag: my-model:7b-mlx
        requires: [apple-silicon]
        runtime_class: apple-mlx
        enforces_schema: false                  # true / false / omitted, see below
      - tag: my-model:7b-fp8
        requires: [cuda, fp8]
        runtime_class: cuda-fp8
      - tag: my-model:7b                        # no requirements: the fallback everywhere
        runtime_class: by-platform              # e.g. apple-gguf on Apple silicon, cuda-gguf on CUDA
  my-embedder:
    variants:
      - tag: my-embedder
```

"Apple-optimised build on a Mac, standard build elsewhere" is one instance of this. The same
mechanism covers quantisation formats, reduced-precision builds for cards that support them,
and anything else where the right artifact depends on the machine.

**Per request:** the router picks a host (§5), looks up the variant recorded for that
(host, logical model), rewrites the request's model field, and forwards. The response body is
left untouched — it names the tag that really ran — and the router adds `X-GPM-Served-Model`.

- **An explicit variant tag is taken literally** and is eligible only where that tag is resident.
  A client may also switch resolution off for a call.
- **A request carrying a structured-output schema never resolves to a variant declared not to
  enforce one.** Some engine back-ends accept a schema and ignore it; silently routing a
  schema-constrained call there turns guaranteed-valid output into best-effort output.
  `enforces_schema` is **three-valued** — `true`, `false`, and unstated. For a
  schema-carrying request the router uses the host's first `true` variant **if it is
  resident**, then any unstated one; a `false` variant is never used, and a host with nothing
  usable is ineligible, so the request moves down the priority order. A model with no catalog
  entry has no declaration and is passed through as it would be to a bare engine.
  Holding both builds costs memory; where they do not both fit, that host simply does not take
  schema-constrained requests.
- **A chat build may say whether it thinks before answering**, `thinking: on | off` (D187), for a
  request that does not say. Unset, the engine's own default stands. The router adds the engine's
  own switch to a chat request naming none — Ollama's API `think`; the OpenAI-shaped path
  `reasoning_effort` (`none`, or `medium` for on), or for vLLM `chat_template_kwargs.enable_thinking`;
  Anthropic's `thinking` (`disabled`, or `adaptive` for on, on `anthropic-api` alone) — as one
  member put in after the opening brace, every other byte as the app sent it. A request that says
  anything of its own (`think`, `reasoning_effort`, `reasoning`, `chat_template_kwargs`,
  `thinking`) is never changed — checked on the path the request arrived on too, so a field a
  translation dropped still counts. One build tag under two names has one default. `off` is
  accepted by Ollama whatever the build; a hosted model that takes no `reasoning_effort` refuses
  it, and `on` is refused by a build that cannot think — set it where the build is known to take
  it.
- **A build may say the languages its input is in** (D351), `languages: [en]` — a
  model prompted in English alone, a speech-to-text model trained on one language — as
  ISO 639-1 codes, lower case, each once. Optional; unset says nothing. Nothing is refused for it at
  request time: an app reads it in `GET /pool/status` (a model's `languages`, where every build of
  it says, and a best entry's `input_languages`) and writes its request accordingly; a best model
  named for a language its builds do not take is refused when the file loads (§3.2).

**A hosted build carries its price** (D164): `price: {input, cached_input, output}` in dollars per
million tokens, `per_minute` for transcription, `audio_input` for sound heard in a chat where the
provider prices it apart (D232) — or `plan: true` — paid by the provider's plan, with
no charge per token (D176): its answers cost nothing against a budget, and the plan's own limit is
the cap, met as any provider's "out of money" is. A hosted variant without one is refused, since
the budget that pays for it could not be counted (D166); a provider with peak and off-peak rates is
priced at its peak. The price in the file is the one the operator saved; the console proposes it
from the provider's API or a public price list (providers.md §8), and nothing is priced unseen. A model whose
variants are all hosted is **hosted-only** (D165): never placed on, rented for or planned onto a
machine, and never in a machine's model set.

### 4.2 Learning a host's capabilities

Capabilities are settled by the cheapest available evidence, in order, and the source recorded:

| # | Evidence | Applies to | In v1 |
|---|---|---|---|
| 1 | Declared in configuration | any host | yes |
| 2 | Implied by how the pool created it (the provider offer's hardware, the image used) | rented hosts | yes |
| 3 | Inspected over an existing SSH connection, or locally | `tunnel` hosts, `local` | yes |
| 4 | **Behavioural probe** — try the preferred variant with a short generation and a schema-constrained call; on success record the capability, on failure record its absence and never retry. Re-examined only when the engine version or host identity changes, or on operator request | hosts reachable only over `http` / `https` and still unknown | **post-v1** |

**A rented host's accelerator platform is its offer's** (D303): `cuda` where the offer said
NVIDIA's cards, `rocm` where it said AMD's — the offer the machine was bid on, fixed at the rent
and kept with the host — and never a label typed for every rented machine alike. Its other labels are
`rented.capabilities`, less any platform label there, which narrows the search instead
(supervisor §6.1). The builds a rented host is given, the tags it must hold, its published
capabilities and a capacity profile's `capability` all read that one set, so a build requiring
`cuda` resolves on a rented machine whose offer said so, and its runtime class (§4.3) is
`cuda-<engine>` where the catalog types none — `rocm-<engine>` for a machine of AMD's cards
(Ollama's: `rocm-ollama`, D309). The
platform is the offer's however the machine came to be searched for on it — a profile's own list,
or a search after the first found no offer that passes (D328). A host rented before its platform was recorded
keeps `rented.capabilities` exactly as typed — the builds it was rented with, and the runtime
class it had — until it is replaced.

Hosts the pool rents are **never probed by download**: pulling a multi-gigabyte variant onto a
host that bills per gigabyte, to learn something the offer already stated, is pure cost. An
unknown capability never blocks a request — the host serves its no-requirements variant.

A (host, model) pair whose preferred variant later fails or corrupts is demoted to the next
variant for that pair only, with an event logged.

### 4.3 Runtime class

Different builds of the "same" model are not output-equivalent, and the same build behaves
differently across back-ends. Every (host, served variant) pair therefore has a **runtime
class**, derived from the variant and the host's platform, never typed in by hand.

- A request may **pin** the classes it accepts (`X-GPM-Runtime-Class`). Pinning is eligibility,
  applied before priority. It states a requirement on the output, not on where the GPU is.
- **Unpinned is the default**, and with local-first routing an unpinned workload is served by
  several classes — including, because each call is routed independently, **within one
  multi-call session**. This is accepted, and handled by recording rather than preventing:

  1. The pool records *(model requested, model served, runtime class, host)* for every call. The
     model name alone is not enough: a model with a single build runs under the same tag on
     different platforms.
  2. The record must be joinable onto whatever the adopter analyses — by session id and
     timestamp from the pool's request log at minimum.
  3. The adopter's first real run includes a **per-class comparison** of whatever behaviour
     matters to them. Random per-call assignment makes this a sound equivalence test.
  4. If classes differ materially, switch on `session_build_consistency`: the class that served
     a session's first call becomes an eligibility filter for the rest of that session. This is
     not host affinity — any host of the same class may serve any call, so priority and failover
     keep working.

  Recording detects mixing; it cannot repair a mixed dataset. The remedy is to switch the option
  on and regenerate. *(The switch is post-v1; pinning is in v1.)*

### 4.4 What a request asks for, and what a build accepts (D142, D143)

A request's path is its **kind** — chat, embeddings, transcription, ranking — and a build serves
the kinds its catalog variant lists in `serves` (unset: chat and embeddings). A request carrying a
picture or sound goes to a build whose `inputs` list it, else to one that states nothing; a build
whose list leaves it out is never used. That is the structured-output guard's three-valued rule
(§4.1), for every input. On hosts whose engine can say what a build accepts — Ollama, per
version — dispatch narrows the declaration by what the host reports.

```yaml
catalog:
  my-speech-model:
    variants:
      - { tag: "owner/my-speech-model", engine: "vllm", serves: [transcribe] }
      - { tag: "owner/my-speech-model-ggml/model-q5_0.bin", engine: "whisper-cpp", serves: [transcribe] }
  my-vision-model:
    variants:
      - { tag: "owner/my-vision-model", engine: "vllm", inputs: [image] }
      - { tag: "my-vision-model:7b" }        # Ollama: what it accepts is read from the host
```

**Refused or waited for.** When no build of the model that any configured host, rented profile or
rented engine could hold would take the request, the answer is `400 kind_not_served` or `400
input_not_accepted`, at once — computed when the configuration loads. A name is read as dispatch
reads it: a catalogued model first, then a build tag. When such a build exists but no ready host
holds one, it is `503 no_eligible_host`, as for a schema requirement — unless what the request
carries is the only thing in the way: every configured host that could hold an accepting build is
ready and either does not hold it or reports through its engine that it does not take the input,
no host the pool could rent would, and no host has failed this request already. That is `400
input_not_accepted`. A host that is not ready, or one the request failed on, may be the one that
takes it, so either is a `503`.

**Waited for, or an operator's to act on.** A `503` with an app key is `no_lease` — which the SDK
does not wait out — when no host the request may be served from holds the model and nothing will
come to: no configured machine of the pool's lists it (a host out of service does not count: it
is back only by an operator's hand); no hosted API holds it that the request may reach through
`bursts.hosted`; no rented machine holds it, nor would one the pool rents for the shared workload
(its rented profiles' models, or the set's), while a shared lease that may rent is open and within
its hours. Read from the router's own copy of the host and lease tables, refreshed on its poll —
and, before it says so where an open lease could change the answer (the pool rents machines
that would hold the model, or a rented machine of the shared workload holds it), the lease table
once more by a read begun after the request arrived (at most one every quarter second, off the
request's event loop, shared by the requests waiting for it), so a lease opened before the
request is never answered `no_lease`; a read that fails answers as before. A change to the
configuration — a host back in service, renting set up, a profile added — is seen at the router's
next read of the file, as for everything else it serves under. A rented machine counts only
while such a lease is open: without one it is leaving, and nothing rents it back. Every
other case is answered as before (`preparing`, `hosts_unreachable`, `no_eligible_host`) — but one.

**A machine being rented for it.** Where such a lease *is* open, a request with an app key for a
model that only a machine the pool rents could serve — no configured machine in service holds it
(`models_only_rented`, computed from the configuration alone), and no hosted API the request may
reach does — that every machine the lease could rent for it would serve (its path's engine, its
kind, what it carries, a schema or runtime class asked for: `rented_machines_for`), and that no
ready machine serves is answered `503 machine_starting` (`Retry-After` 30 s),
the detail saying a machine is being rented for it or naming the rented machine on its way (D315).
Never to a workload's key, nor to a request kept off rented machines. The request's log row carries
that reason, and the supervisor counts those rows — the last minute's — as asking for a machine for
the model ([supervisor.md](supervisor.md) §5.2): read from the router's own snapshot, nothing added
to the request's path but that.

A host whose agent installs its engine (S9) takes `engine_version`: `latest` (the default) or a
pinned version, which the agent installs and the supervisor switches to when the host is idle
and drained ([supervisor.md](supervisor.md) §3.1). Ignored, and said so in plan, for a host whose
agent's owner has not allowed installs.

Such a host may also name **`engine: auto`** (D161): its agent runs vLLM on Linux with an NVIDIA
card of compute capability 8.0 or higher (Ampere onward) and the driver vLLM's locked set needs,
and Ollama anywhere else, and the pool routes to it as the engine it chose
([supervisor.md](supervisor.md) §3.2). A model the chosen engine cannot hold on that card — its
build's precision beyond the card's generation, or the set beyond its memory — is shown as a
configuration problem, as for any host. Each model an `auto` host holds needs a build for both
engines in the catalog, or the configuration is refused naming the model; `auto` on a host whose
agent does not install engines is refused too, since nothing on the machine could act on it. Its `engine_version` is `latest` only: a pinned number names no engine until the agent has chosen one, and the same number can be a version of either.

A **whisper.cpp host** holds the one build it declares, has one worker, and is reached on loopback
or through a tunnel; it must carry an agent that manages its models, which fetches the build and
runs the server (D148), and its residency is `pinned` — the server cannot load a build on first
use. The server cannot say what it holds, so the host is ready when the server answers **and** its
agent reports it started with the build; while the agent is fetching or starting it the host is
`preparing`, with the agent's progress or error as the reason. Test connection, before the host is
saved, does not expect the server to answer yet.

## 5. Routing

**The request's workload comes first** ([workloads.md](workloads.md) §4, D115): a workload's
request may only reach that workload's hosts — and, while none of them holding the requested model
is ready (per model, D118), a bounded share of the shared workload's, behind the shared
workload's own requests. Everything below is within
what the workload allows.

Strict tiers. A lower tier is touched only when every eligible worker above it is busy.

| Tier | Kind | Why |
|---|---|---|
| 0 — first | `local` | Free, and treated as always up (still probed; an unreachable local engine is skipped, not fed) |
| 10 | `fixed-remote` | Steady capacity that exists whether or not it is used |
| 20 | `rented-interruptible`, `rented-on-demand` | Brought up and down on demand, and may vanish mid-run |
| 30 — last | `hosted` | Paid per token from the pool's hosted budget, which every hosted answer counts towards, and only after a request has waited `bursts.hosted.after_s` for a worker above it — or at once for a model no machine serves (D165) |

Per request:

1. **Eligible hosts** = state `ready` (everything that host holds loaded on a pinned host, on
   disk on an on-demand one); a usable variant of the requested model for this request (§4.1, including
   the schema rule) — one that is loaded, or on disk where it is held on demand or its agent is
   loading it (D283); runtime class
   acceptable if the request pinned one. Priority only orders eligible hosts.
2. Take the **highest-priority tier with an idle worker**.
3. Within that tier, the machine that last answered the request's session for this model, where
   the request names a session (`X-GPM-Session`) and that machine is one of the tier with a free
   worker (D244) — the engine there still holds what it read of the conversation; otherwise the host
   with the lowest `busy / total` workers, ties broken by the host's id. The session's host is
   remembered by who asks (workload and app), for `session_affinity_idle_s` after its last request,
   in the router's memory alone. Never a wait and never across a tier; a hosted API is never
   remembered. `session_affinity: off` turns it off; `across_tiers` is not built.
4. All eligible workers busy → queue, **first come, first served**, bounded by the queue
   timeout. No separate lane for short calls: an embedding request waits its turn like any other.
   No eligible `ready` host at all → `503` with a reason.
5. If the chosen host fails before the first response byte, retry **once** on the next eligible
   host in the same order. A failure mid-stream is surfaced unchanged.
6. **Its model's run limit** (D314; app-contract.md §5 rule 6): the request's workload's `max_run_s`
   for the model it asked for — the shared workload's from `pool.max_run_s` — read from what the
   router already holds. Counted from the request's send to its engine, each attempt its own. It is
   the timeout of the waits the router already makes — for the engine's headers, for an answer it
   holds — and bounds each read of a stream by what is left; no task is added, and a request with no
   limit is not wrapped. A request naming one of the model's builds by its tag is held to the model's
   limit. Past it, the router cancels the wait, which closes the engine's
   connection (D312), frees the worker, and answers `504 run_limit_exceeded` — or, a stream begun,
   closes the app's connection before the stream's end. Not run again, and not counted as the
   host's failure. On a host whose entry for
   the model it runs sets `max_run_s` (§3, D321), that is the limit there instead; read once the
   host is chosen, for each attempt.
7. **The wait for a whole answer, per model and host** (D321; app-contract.md §5 rule 7). A request
   not asked as a stream is sent with a read timeout of its own, read once its host is chosen: the
   run limit of rule 6 where one is set (and 5 s past it, so the limit's own answer is the one
   given); else 3× the slowest recent whole answer of the build on that host; else, never run there,
   3× its slowest on any host — each never under `pool.upstream_read_timeout_s`; else, never run
   anywhere, `pool.first_run_wait_s` (3,600 s). *Recent* is the last 30 days, at most each pair's
   newest 200 runs (`whole_answer.RECENT_S`, `RECENT_RUNS`). The router reads these from the
   `whole_answer_runs` table the supervisor publishes (supervisor.md §4.3) with the host table —
   a lookup, never the request log. Past it: `504 generation_timeout`, not run again, not the host's
   failure, its detail naming the build, the host, the wait and where it came from. A stream keeps
   the host client's read time, `pool.upstream_read_timeout_s`: the longest it may stay silent,
   before its first byte and between its pieces — never a learned total. On a machine whose agent's
   router stands in front of its engine's copies (host-agent.md §2.2), that router waits as long
   as the pool's does: it sets no read limit of its own, and ends the engine's request when the
   pool's router gives up and closes its connection (D322; an older agent cut an
   answer there at an hour, `502 upstream_unavailable`). **The engine is told the same end** (D324):
   every request the router sends a host that is not a hosted API carries `X-GPM-Run-Limit-S`, beside
   `X-GPM-Model` — the run limit of rule 6 where one is set, a stream's too, else a whole answer's
   wait above, each and 5 s more, in whole seconds rounded up; `none`, the engine's longest (7 days),
   where that would reach 604,800 s or the wait has no end, and for a stream with no limit set, which
   the router bounds by its silence alone. The router so gives up first and answers as above, and its
   close ends the engine's run (D312). The agent's router passes it
   on. Never sent to a hosted API.

Two consequences of routing to rented hosts last:

- **Rented hosts go idle first**, so idle release lands on exactly the hosts that cost money.
- **What to rent is the overflow** — demand the higher tiers cannot absorb — and rented hosts
  are released in reverse priority order.

One cost to know: strict priority keeps the slowest local engine permanently busy. It adds
throughput but makes per-request latency uneven. The serving host is recorded per call, so the
effect is visible.

## 6. Request log

Every request is recorded: time, session id if sent, host, worker, model requested, model
served, runtime class, its kind and its body's size (D145), queue wait, latency, token counts,
outcome, the workload it was for, and — for a named app key on the shared pool — its app's name
(`app`, D193; empty for the configured app key and for a workload's key, whose workload names
it). Measures built on output tokens read only the kinds that produce them. It is the source for the
console, for idle detection, for corrupt-output counters, and for the offline join described in
§4.3. It contains **no prompt or completion text**.

**A run stopped at its model's limit** (D314) is `failed`, reason `run_limit_exceeded`: status
`504`, or the status a stream was sent with where one was cut. Its host's failures are not counted.

**Whether a host was asked for its answer whole** (D321): `whole` is 1 where the app asked for no
stream, 0 for a stream — and for a `/v1/predict` asking `progress`, whose end may be its engine's
(D324) — on each row that names a host — NULL where none was asked, and on rows
written before it. The supervisor learns the wait for a whole answer from the `ok` rows marked 1
(§5 rule 7), through a partial index of them (`request_log_whole`). A whole answer cut at its wait
is `failed`, reason `generation_timeout`, its `detail` the wait and where it came from in figures
(`waited 900 s: learned, 12 run(s), slowest 300.0 s`).

**Why an engine refused** (D261): where an engine answers `4xx` or `5xx` with a JSON error, the
router keeps its code as `reason` where it is one (lowercase letters and `_`, at most 40) and, where
the error carries memory figures (`error.memory`), writes them
as `detail` itself from the numbers alone — `needs 13.44 GB; available 8.64 GB; reserved 2.00 GB; kept
for other requests 0.00 GB`. The engine's own words are never kept: they may repeat what the app sent.
At most 64 KB of the refusal is read for it.

The router only writes it, off its request path. **The supervisor folds it into hourly stats**
(D194, [supervisor.md](supervisor.md) §4.1) — per app, model, host, provider and kind — and
**prunes it** after `stats.keep_requests_days` (default 30, D195), never a row not yet folded and
never, within 32 days, a row that carries a hosted cost, which the budgets read. The measures
that read the newest rows whatever their age — a build's latency at a card (D156) and the
machine record (D69) — keep theirs: the prune spares the newest 20 000 rows each reads.
