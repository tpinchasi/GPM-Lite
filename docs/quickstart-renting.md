# Adding rented capacity

This adds a marketplace provider to a pool that already works
([quickstart.md](quickstart.md)). From here on the pool can spend your money, so the order of
this guide is deliberate: the limits first, then a look at the market that costs nothing, then
one small host, and only then leaving it unattended.

Everything below can be done from the console at `/ui` as well as the command line. Nothing is
console-only.
The commands are written as run from a clone (`uv run gpm …`); with the pool installed from a
release, drop the `uv run`.

## The one rule worth learning first

**A lease is the only thing that can spend.** Configuration never spends — you can set up a
provider, tighten ceilings and browse the market all day without renting anything. A lease is
what grants the authority, and a lease that may rent **cannot be opened without a dollar cap**.

Two limits sit above every lease and cannot be loosened by one:

| Limit | Ships as | What it stops |
|---|---|---|
| `max_rented_hosts` | 1 | A bug or a bad strategy renting a fleet |
| `max_hourly_burn` | $1.00/h | The total rate across every rented host |

And two more inside the rented section:

| Limit | Ships as | What it stops |
|---|---|---|
| `offer_policy.max_all_in_hourly` | required, no default | A single host costing more than you meant — machines above it are not considered, and bids stop at it |
| `on_demand_crossover` | 0.8 | Paying near the on-demand price for a host that can still be evicted |

## 1. Add the provider account, with its credential

The account credential is **never written in configuration**, so it cannot end up in a file you
commit. Give it in one of two ways:

- **On the console**: *Providers → Add provider*, choose the provider, and paste the credential.
  It is tested against the provider (which spends nothing) and kept by the supervisor in an
  owner-only file. The account is listed at once, with no restart.
- **In the supervisor's environment**, before it starts:

  ```sh
  export VAST_API_KEY=...        # RunPod: RUNPOD_API_KEY
  ```

  If both are given, the one typed into the console is used. A variable you name yourself on
  the account (`credential_env`) always wins.

Adding the account rents nothing. Until the search below names both a disk floor and an hourly
ceiling, the pool rents nothing and no lease that may rent can be opened. Until then, *Rented
capacity* shows **Set up renting**, which asks for exactly those, the engine and the models.

The credential never leaves the supervisor's process. What goes onto a rented host is the per-instance
credential the provider itself injects there, which can only stop or destroy that one instance.

## 2. Describe what you are willing to rent

Add to `pool.yaml`:

```yaml
limits:
  max_rented_hosts: 1          # start here; raise it once you trust the setup
  max_hourly_burn: 0.50

rented:
  providers:
    vast: { type: vast }       # a connection: a name, and the provider plug-in it uses
  engine: ollama               # or vllm, the default for rented hosts: whichever your models have builds for
  # image: left out — new hosts start from the engine's newest stable release, kept current (below)
  workers: 2                   # per card: a two-card machine runs twice this
  capabilities: [cuda]
  ssh_key: ~/.ssh/id_ed25519   # the pool installs its public half on each host it rents

  offer_policy:                # hard filters. Never relaxed unattended
    min_gpu_memory_gb: 24      # raised to what the model needs where that is more
    min_disk_gb: 40            # the disk each host is rented with, and the least a machine must offer
    max_all_in_hourly: 0.30    # the most per host per hour, all-in with that disk — bids stop here
    max_download_per_gb: 0.01
    min_download_mbps: 100
    min_reliability: 0.95
    verified_only: true
    exclude_hardware: ["CMP"]  # mining cards pass every numeric filter and run nothing

  bidding:
    strategy: floor_plus_premium
    premium: 0.02              # absolute, not a multiplier: floors span an order of magnitude

  teardown:
    idle_minutes: 2            # idle time, not the hourly rate, is what actually costs you
    deadman_minutes: 20
    deadman_action: destroy
```

A rented machine holds one model. Which, and its build, can be named as **model profiles** — one
model each (`rented.model_profiles` and `rent_profiles` — easiest from the console's *Rented capacity →
Engine & models* tab, which searches the model hub and Ollama's library for you). What a
profile holds sets the least card and disk searched for: the pool works it out from the
builds' sizes and raises the two minimums above where it has to, never lowering yours.
Each machine runs its profile's engine, so profiles on different engines — a chat model on
Ollama, an image model in a container — are rented side by side: [several-engines.md](several-engines.md).

Check it before it takes effect — this is what the console's Apply button does for you:

```sh
uv run gpm config plan -f pool.yaml
```

Anything that *loosens* a limit — raising a ceiling, the burn cap or the host count — is
reported as needing the value typed again, and `gpm config apply` refuses it without `--yes`.
That is the guard against a misplaced decimal point.

## 3. Look at the market. This spends nothing

```sh
uv run gpm account       # is the credential valid, how much credit is left
uv run gpm market        # the real offer pipeline, read-only
```

`market` runs the same filters and the same bid strategy the supervisor would, and shows you
what passed, what did not, and why:

```
seen 100 | passed 4 | rejected by filter: {'all-in ceiling': 79, 'download price': 9, 'bid': 5}
  1x RTX A4500    floor 0.067  bid 0.079  on-demand 0.098  dl $0.0026/GB  rel 0.971
```

Move a ceiling in the console's form and watch "4 pass" become "0 pass". That is the fastest
way to learn what each number does, and it costs nothing.

## 4. Prepare one host, deliberately

Before trusting anything unattended, rent one host on purpose and watch it:

```sh
uv run gpm host prepare --max-spend 1.00 --max-hours 1
```

Preparing is its own small lease with its own cap; it borrows authority from nothing else. It
rents the offer expected to cost least — a bid, a spot price or an on-demand one, as `rented.mode`
allows (`cheaper`, both, unless the file names one: D320; `--kind` narrows it) — brings the
instance up, arms the dead-man timer, opens a tunnel, downloads the one model it is rented for, verifies
it is resident, sizes the workers, and then joins the pool.

Watch it, then end it:

```sh
uv run gpm events          # every decision with the numbers behind it
uv run gpm status
uv run gpm down --all      # destroy everything rented, now, verified
```

`down --all` is the panic button. It is in the console's header on every screen.

## 5. Let it rent on its own

Now open a real lease. Overflow — demand your local and fixed hosts cannot absorb — is what
drives renting:

```sh
uv run gpm lease open --workers 8 --max-hours 4 --max-spend 5.00 --allow-rent
```

From here the supervisor will, unattended and within your caps: rent when overflow persists
(120 s by default, because a short burst is not worth a multi-gigabyte download), one host at a
time; recover when the market outbids you, choosing between re-bidding on the same machine and
moving elsewhere by which is cheaper over the hours the lease has left; release a host that has
been idle for ten minutes; and stop the lease before its dollar cap.

Close it when you are done — or let its time limit do it:

```sh
uv run gpm lease close <lease-id>
```

## 6. A second provider, beside the first

A pool may rent from several providers at once; each is a **provider account** under
`rented.providers`, at most one per provider:

```yaml
rented:
  providers:
    vast:   { type: vast }
    runpod: { type: runpod }   # RUNPOD_API_KEY, or a credential typed in
```

Vast and RunPod ship with the framework; another provider is a plug-in (see
[writing-a-plugin.md](writing-a-plugin.md)).

- **RunPod** rents on demand only (it offers no spot), from its Secure and Community clouds
  (`settings: { clouds: [SECURE] }` for one). Its pods hold none of your account's SSH keys, so it
  needs `rented.ssh_key` (§2) with the `.pub` beside it; without them, adding it is refused (D210). It does not report a machine's download speed or
  reliability, so its offers carry stated defaults (`assumed_download_mbps`,
  `assumed_reliability`), marked *assumed* wherever they are shown. Its hosts get the dead-man
  timer: a pod's own key, which RunPod puts in every pod, ends that pod and cannot list, create or
  read anything else of the account. RunPod runs the pool's start-up script in place of the image's
  own entrypoint; the pool starts Ollama and vLLM itself (D177), so no `rented.engine_start` is
  needed. An image the host agent runs on must carry python3. Its SSH daemon is started for you.

- **A credential can be typed into the console** — Providers → Add provider, or
  *Type in a credential* on an account's card. It is tested, kept by the supervisor in an
  owner-only file, and never shown again. The supervisor's environment still works
  (`VAST_API_KEY`, or a connection's own `credential_env`), and a `credential_env` always wins.
- **Every search asks every enabled provider**, and every rental takes what is expected to cost
  least per worker-hour across all of them — a bid, a **spot** price (a provider's own
  interruptible price, paid as listed and never bid on), or on demand — counting what being
  taken away would cost.
- **A provider without a dead-man timer** serves only short leases
  (`teardown.max_hours_without_deadman`): a longer lease rents elsewhere.
- **Every change to a provider account takes effect at once**, with no restart: adding one,
  turning it on or off, renaming it, changing its settings, removing it. A rename keeps its
  credential and the day's search use. The configuration plan asks you to type the name of a
  provider you turn on, and refuses to remove one the pool still holds hosts at — release them
  first. (A third-party plug-in written to the first plug-in interface still needs a restart for
  new settings.)
- **An account's address is fixed once it is added.** To point at a different API address,
  remove the account and add it again.
- `enabled: false` stops searching and renting there; its hosts stay until released, and are
  still watched and charged.

## Which engine image a rented host runs

With no `rented.image`, a new host starts from the **newest stable release** of its engine's
official image: `ollama/ollama`, or `vllm/vllm-openai` for NVIDIA drivers 580 and newer. A
machine whose driver is 550 or newer but below 580 gets vLLM's CUDA 12.9 build, **pinned** to its
last release, `v0.32.0-cu129`, by its digest: vLLM publishes no newer one, so those machines stay
on vLLM 0.32 and serve only what it can. A machine whose provider says only its CUDA version
(RunPod) needs CUDA 13.0 or later for vLLM.

- The supervisor checks Docker Hub every six hours, in the background. It takes only release
  versions: never `latest`, a nightly, a release candidate, or another accelerator's build.
- **A new release is on trial** until a host started from it serves. If two hosts started from
  it never answer, it is dropped: new hosts go back to the release before, and the pool does not
  take the dropped one again by itself.
- Hosts already running keep their image.
- Ollama's machines on AMD's cards (`-rocm` images) follow and judge a release of their own: a
  release that fails on AMD's machines sends only them back, and the reverse, so the two makers'
  machines may run different versions.
- The console's *Rented capacity → Engine* tab shows the image in use, whether it is on trial,
  and any release dropped — for each maker's machines where both may be rented.
- **To pin an image**, name it: `rented.image: ollama/ollama:0.40.15`, or `rented.images` for one
  per driver. `rented.image: latest` means the newest release, as when it is left out.

The pool starts the engine itself on the host, so any image works on providers that skip an
image's own start command (Vast's SSH mode, RunPod).

## What protects you if everything goes wrong

| If | Then |
|---|---|
| The strategy returns a silly bid | The supervisor clamps it to both ceilings *after* it returns |
| The provider's charges run ahead of the pool's estimate | Caps are enforced on the higher figure, less the safety margin |
| The supervisor crashes | Routing continues; the **dead-man timer on each host** ends it after 20 minutes of no heartbeat *and* no inference |
| The whole machine dies | Same timer. Then lease expiry. Then the orphan sweep at next start |
| An instance exists that the pool never intended | The sweep destroys it — matched on the pool's own `gpm/<pool>/` label, so another tool's instances are left alone |
| A destroy silently fails | It is not counted as released until the provider's listing no longer shows it |
| You restart the supervisor | It adopts the hosts it already had instead of sweeping them |

## Costs worth knowing before your first bill

- **Idle time dominates.** A host you forgot about costs more than a slightly worse bid.
- **Downloads are charged per gigabyte** on most marketplaces, so a host that lives ten minutes
  can cost more in download than in compute. That is why ranking amortises download cost over
  the hours the lease expects.
- **A stopped instance still bills storage**, which is why the dead-man timer destroys rather
  than stops by default.

## The thing the design does not protect you from

The operator of a rented marketplace host can read everything sent to it — prompts and
completions included. A tunnel or TLS protects the wire, not the machine. If your data would
not be safe shown to a stranger, do not put marketplace hosts in that pool. See
[threat-model.md](threat-model.md) T7.
