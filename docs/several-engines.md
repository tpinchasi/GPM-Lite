# Several engines in one pool

One pool can rent machines that run different engines side by side: a chat model on Ollama, a
larger chat model or a speech model on vLLM. Applications still know one URL and one
key. They name a model, and the pool sends the request to a machine that runs it.

This guide is for the pool's operator (sections 1–4) and for an application's developer (section
5). It assumes a pool that already rents ([quickstart-renting.md](quickstart-renting.md)).

The file used throughout is [examples/pool-two-engines.yaml](../examples/pool-two-engines.yaml),
the operator's side.

## How it works, in one rule

**A rented machine runs its profile's engine.** A *model profile* names the one model a machine
holds, and its build. Its engine is the engine its build names:

| Profile | Its build | The machine runs |
|---|---|---|
| `chat: [gemma4:31b]` | `gemma4:31b`, an Ollama build | Ollama |
| `big: [big-chat]` | `Qwen/Qwen3-32B-AWQ`, a vLLM build | vLLM |
| `speech: {whisper: openai/whisper-large-v3-turbo}` | a vLLM build | vLLM |

- **One machine holds one model.** A profile naming more than one is refused when the file loads;
  make a profile for each of them.
- **A profile whose build names no engine** runs `rented.engine`. That setting is also
  the engine of a workload that names no profile.
- **A profile's build must be one its engine can fetch**: an `owner/name` repository for
  vLLM; anything for Ollama. A vLLM profile holding an Ollama tag such as `gemma4:31b` is refused
  when the file loads, rather than renting machines that never become ready.
- **A model listed alone** (`chat: [gemma4:31b]`) uses the one build of it a rented machine can
  run. A model with several such builds needs the build named: `chat: {gemma4:31b: gemma4:31b}`.

Each rented host's record keeps the engine it runs, so the router, the console and a restarted
supervisor follow the machine, not what the pool would buy now.

## 1. The pool's file

The parts that matter, from [examples/pool-two-engines.yaml](../examples/pool-two-engines.yaml):

```yaml
catalog:
  gemma4:31b:
    variants:
      - { tag: "gemma4:31b", engine: ollama }
  big-chat:
    variants:
      - { tag: "Qwen/Qwen3-32B-AWQ", engine: vllm, size_gb: 19.0 }

rented:
  model_profiles:
    chat: [gemma4:31b]
    big: [big-chat]
  rent_profiles: [chat, big]        # what the pool may rent machines as
  engine: ollama
  offer_policy: { min_gpu_memory_gb: 24, min_disk_gb: 100, max_all_in_hourly: 0.80 }
```

**How each engine's machines start.** `rented.engine`'s machines start as the top-level settings
say: `image`, `engine_start`, `engine_options`, `engine_port`. Another engine's start as
`rented.engine_setup.<engine>` says, with the same fields, or with that engine's defaults where it
has no entry.

**One search, sized per profile.** `offer_policy` applies to every profile. The least card memory
and disk are raised for each profile to what its builds need, never lowered. A card must hold a
build's weights plus a tenth, plus about 3 GB of working memory, within 90% of the card. So
`big-chat`'s `size_gb: 19.0` makes its machines search for a card of at least **27 GB**:
32 GB and 48 GB cards qualify, 24 GB ones do not. `chat` machines search from 24 GB, or from what
`gemma4:31b`'s measured size needs. The price ceiling, `max_all_in_hourly`, is shared: set it for
the dearest profile, knowing the cheaper profile's machines may cost up to it too.

**Check it before it takes effect.** This spends nothing:

```sh
gpm config plan -f pool.yaml      # what changes, and anything refused
gpm config apply -f pool.yaml     # --yes where it loosens a limit
```

A pool that is not set up to rent reads the file as before: profiles are only checked against
their engines once renting is set up.

## 2. From the console

The console is at the control address, `/ui` (`http://127.0.0.1:8081/ui` by default), with the
admin key. These steps build the same pool as section 1's file, from a pool that does not yet
have it: a profile already written there (`big`) is refused as a name in use. Every step below has a screen. **Configuration** is the console's file editor: its
*Validate*, *Plan* and *Apply* do what `gpm config validate|plan|apply` do, for anything the
screens do not cover.

1. **Provider accounts.** *Providers → Add provider*: pick the provider, name it, give its
   credential, *Test it*, then *Add provider*. A connection already there is turned on from its
   card (*Turn on*).
   - **RunPod needs the pool's SSH key** (`rented.ssh_key`): RunPod puts no account key on a
     machine. Below the provider cards, **The pool's SSH key** shows the path the pool has (*now*),
     whether it can be used (*usable*: the private key and the `.pub` beside it are there on the
     pool's machine, or which is missing) and which accounts need it (*needed by*; one turned
     off is marked *(off)*). Type the path into *Private key on the pool's machine*
     (`~/.ssh/id_ed25519`), then *Save key path*: it shows what the change does ("Saving it
     will:") and writes it once you confirm. Only the path is sent; the key never leaves the
     pool's machine. Without a usable key, turning RunPod on is
     refused, saying so, and so is *Remove* while RunPod is on.
2. **The hub's read-only token**, for weights fetched from the hub, and for a gated model after
   accepting its terms on the hub. *Models → Model hub tokens*: *Read-only
   token → Type in*, paste it, *Test and save*. The pool asks the hub who the token is; one that can
   write is refused. The panel then says *saved* and when — never the token. It is offered only
   over HTTPS or on the pool's own machine.
3. **The profiles.** *Rented capacity → Profiles*:
   - *+ New profile*, name it (`chat`), tick *rent*, then *+ Add a model…*: the finder searches
     the pool's models, Ollama's library and the hub, and one click adds the model with its
     variant; a model new to the pool is added to it in the same save. The finder's **Engine**
     column says which engine each variant runs; *any* is a build that names none.
   - Each card says the engine its machines run (*runs ollama*). A profile holds one model:
     *Replace the model…* swaps it, and the profile takes the new variant's engine; for another
     model, make another profile.
   - *Builds that name no engine, and workloads without a profile, run on* sets `rented.engine`.
   - *Machine setup* has a tab per engine a ticked profile runs, `rented.engine` first: each
     engine's image, options and start.
   - *Save to configuration* shows the plan first — "Saving it will:" and each change, or why it is
     refused, with nothing written — and writes it as one change, comments kept, once you confirm.
     If the file changed after the plan was shown, nothing is written and it says so: look again.
     A change that loosens a limit is confirmed in the same dialog by typing its new value.
     Machines already rented keep what they were bought with.
4. **What to rent.** *Rented capacity → Finding machines*: `min_gpu_memory_gb`, `min_disk_gb`,
   `max_all_in_hourly` and the other filters, *Try these* to see the market (spends nothing), then
   *Save to configuration*. Under it the console says what the next machine is bought as and the
   card and disk it needs.
5. **Let it rent.** *Leases → Open a lease*: workers, hours, *Max spend*, tick *May rent*, then
   *Open lease*. It shows the worst case and asks to confirm. Read section 3 first: the workers
   and hours decide whether anything is rented at all.
6. **Watch it.** *Rented capacity → Hosts*: each rented machine's *Serving* cell shows what it was
   bought for and, under it, its engine and profile (`vllm · profile big`).
7. **A workload on one profile.** *Workloads → New workload*: pick the model, and *Profile*
   lists the profiles that hold the model picked, each with its engine, and *None:
   `rented.engine`'s builds*. Where `rented.engine` cannot run a model picked (`big-chat`
   here), the profile that holds it is picked for you. *Plan*, then *Create* (section 3).

## 3. Making it rent

Nothing rents without a lease. A lease or workload rents its first machines when it starts,
whether or not requests come. There are two ways, and they rent differently.

**A workload rents for the models it names.** It has machines of its own, its own key (`gpmw_…`),
and a budget it cannot pass. Only requests made with that key reach its machines; the pool's app
keys do not. So it suits one program and one model. A workload for a model `rented.engine` cannot
run names the profile that holds it:

```sh
gpm workload create long-answers --model big-chat --latency 60 --parallel 1 \
    --profile big --hours 2 --max-spend 3
```

Without `--profile`, a workload is given `rented.engine`'s builds; for `big-chat` in this
pool that is refused with "has no build rented hosts can serve (…); name a profile that holds it:
big". A workload names one profile, and a profile holds one model, so a workload naming one
serves that model alone.

The console's *New workload* form names the profile the same way (section 2, step 9), and so can
a program with a provisioning key (section 5): `profile="big"`.

**A shared lease is what serves an application's app key** — section 5's program, one key for both
models.

It rents up to a number of workers. Its `workers` is how many workers the pool
should have ready in all. While it is open and may rent, the supervisor rents machines until the
workers of every host the pool has — ready, or a rented machine still coming up — reach that
number. That includes your own machines and hosted APIs, as well as the rented machines. Machines
of different profiles are rented together, in the same pass; a second machine of a profile waits
until the first one is ready (D213, with `rented.scale.one_at_a_time` on, the default). Each
machine it rents is bought as a profile, chosen in this order:

1. a profile holding a model no host serves (the first such model, in the order profiles are
   listed);
2. the profile of a machine this lease lost to an eviction, held for its replacement;
3. the profile whose model's requests are waiting most;
4. the one with the fewest hosts.

So:
- **Count the workers you already have.** A rented machine adds `rented.workers` per card (1 by
  default), unless a capacity profile matching its card says otherwise. With no other hosts and
  one-card machines, one machine of each of two profiles needs `--workers 2`; add the workers your
  own ready hosts already give (the console's *Hosts* screen lists them). A lease whose workers
  your own machines already supply rents nothing. A machine with two cards gives two workers and
  may meet the count alone: check what the first machine runs (*Rented capacity → Hosts*) and
  raise the lease's workers if the second profile was not rented.
- **Give it more than an hour.** A lease with less time left than `rented.scale.min_useful_hours`
  (1 by default) rents nothing; the console's *Open a lease* starts at 1 hour.
- **It costs from the start.** Machines are rented as soon as the lease opens. One left idle for
  `rented.teardown.idle_minutes` (2 by default) is idle: still running and paid for. It is destroyed after `destroy_idle_minutes` (5 by
  default), or when the lease ends. Once idle, only waiting requests bring capacity back.

```sh
gpm lease open --allow-rent --workers 2 --max-hours 3 --max-spend 5
```

## 4. What it does not do

- **Two models on one machine.** A machine holds one model, and runs one engine. Two models are
  two profiles, so two machines.
- **A price ceiling per profile.** The offer policy is the pool's; only card memory and disk are
  raised per profile.
- **A shared lease aimed at one model.** It rents to a worker count; which profile each machine is
  follows the order above. A workload rents for a particular model, but only its own key reaches it.
- **One workload over two engines.** A workload names at most one profile, and a profile holds one
  model.

## 5. From an application

Nothing changes for an application. It has one URL and one key. It names a model, and does not
know which engine runs it or where:

```python
from gpm_client import PoolClient, RetryPolicy

with PoolClient(retry_policy=RetryPolicy(max_wait_s=1800)) as pool:   # GPM_URL, GPM_API_KEY
    question = [{"role": "user", "content": "Describe a lighthouse at dusk in one sentence."}]
    quick = pool.chat("gemma4:31b", question)
    longer = pool.chat("big-chat", question)

print(quick.host, longer.host)      # which machine answered each
```

- **Both models** are called as any chat model: `chat()`, OpenAI's chat API, through the pool.
  The application does not know that one runs on Ollama and the other on vLLM.
- **A request for a model no machine holds yet waits — while one is coming.** The pool answers
  "not now", and the SDK retries until a machine is ready or `max_wait_s` has passed, then raises
  `PoolUnavailable`. A machine being rented takes minutes: the search, its start, and the
  download. Whether one is rented at all is the operator's lease (section 3): with an app key and
  no lease open that may rent, the pool answers `no_lease` and the SDK raises `PoolUnavailable` at
  once rather than wait for a machine nothing will rent (`RetryPolicy(wait_without_lease=True)`
  waits anyway). With an app key, a workload's machines are not yours to use. `on_wait` lets
  your program say it is waiting rather than sit silent.
- **What answered**: `served_model`, `host` and `wait_s` on each answer.

**A program's own workload on another engine.** A program given a provisioning key (the client
README, section 3) names the profile when it creates a workload, as the operator does:

```python
from gpm_client import WorkloadProvisioner

with WorkloadProvisioner() as provisioner:            # GPM_URL, GPM_PROVISIONING_KEY
    with provisioner.workload("big-chat", latency_s=60, parallel=1, hours=2, max_spend=3,
                              profile="big") as w:
        reply = w.client.chat("big-chat", [{"role": "user", "content": "Summarise this report."}])
```

The key's grant still decides the models and the money; the profile only picks which build its
machines fetch, and so their engine.

**The SDK cannot change the pool.** An app key, or a program's provisioning key, never reaches the
control API. Profiles, engines, providers and the shared leases are the operator's: the console,
`gpm` and the control API (sections 1–3). A provisioning key creates and ends only its own
workloads, within its grant.
