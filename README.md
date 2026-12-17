# GPM-Lite — GPU Hosts Pool Management

**One endpoint and one key for your applications; the GPUs behind it can be anywhere.** GPM-Lite
keeps a pool of model-serving hosts — the machine you are on, fixed remote machines, hosted
model APIs, and GPUs rented on [Vast.ai](https://vast.ai) and [RunPod](https://www.runpod.io) —
routes each request to a free worker on the best available host, and does the renting, bidding,
recovery and tear-down itself. Renting happens only under a **lease with a dollar cap**: nothing
spends without one.

## Rent a GPU, serve a model, chat, give it back — in one block

With a provisioning key from the pool's operator, a program creates its own capacity:

```python
import os
from gpm_client import WorkloadProvisioner

with WorkloadProvisioner(os.environ["GPM_URL"], os.environ["GPM_PROVISIONING_KEY"]) as gpm:
    with gpm.workload("gemma4:26b", latency_s=30, parallel=4, hours=1, max_spend=3.00,
                      wait_until="serving") as w:
        reply = w.client.chat("gemma4:26b", [{"role": "user", "content": "Hello from a rented GPU"}])
        print(reply.content)
# Leaving the block ends the workload and releases the machine.
```

`workload(...)` asks the pool for capacity sized for 4 requests at once, each answered within 30
seconds; the pool rents a machine under a lease capped at $3 and one hour, `wait_until="serving"`
waits until the model is served there, and `w.client` is a client bound to a key made for this
workload alone. The model must be in the pool's catalog and named by the key's grant. The same
program is [examples/one_block.py](examples/one_block.py), and the test suite makes these calls
against the fake provider
(`tests/test_provisioning.py::test_the_one_block_example_rents_serves_chats_and_ends`).

The operator grants the key once, with its own limits — models, dollars per workload, dollars
per day, hours, workloads at once:

```sh
export GPM_ADMIN_KEY=gpmx_...         # the operator's admin key (never commit it)
uv run gpm provisioner create my-app --models gemma4:26b \
    --max-spend 5 --max-spend-per-day 10 --max-hours 4 --max-open 1
```

and the pool must allow programs to provision at all, under a pool-wide daily cap
(`provisioning: {enabled: true, max_spend_per_day: 20}` in `pool.yaml`). A provisioning key can
create and end its own workloads and nothing else: it cannot request a completion and cannot
reach the control API. More in [client/README.md](client/README.md) and
[docs/spec/workloads.md](docs/spec/workloads.md).

## What it supports

- **Hosts**: the local machine; fixed remote machines over `http`, `https` or an SSH tunnel;
  hosted model APIs (OpenAI-compatible, Anthropic, Gemini), paid per token from a budget the
  operator sets; and machines rented on Vast.ai and RunPod, found, bid on, recovered and released
  by the pool.
- **Engines**: [Ollama](https://ollama.com), [vLLM](https://docs.vllm.ai) and
  [whisper.cpp](https://github.com/ggml-org/whisper.cpp), on NVIDIA and AMD cards (and Apple
  silicon for Ollama and whisper.cpp). An optional host agent installs and runs them on machines
  you own, and runs on every machine the pool rents.
- **Requests**: chat (with pictures as input), completions, embeddings, ranking and speech to
  text, through OpenAI's API (`/v1/chat/completions` and the rest) and Anthropic's
  (`/v1/messages`) — so OpenAI's and Anthropic's own clients work against the pool too.
- **Workloads**: capacity reserved for one program, with its own key, latency target and budget —
  created by the operator, or by the program itself with a provisioning key.
- **A console** (static HTML/JS, no build step) and a `gpm` command for everything an operator does.

## The safety model

- **Nothing rents without a lease**, and a lease that can rent must have a dollar cap. The
  supervisor re-checks every cap and ceiling after a strategy decides; strategies only advise.
- **Keys are never interchangeable.** An app key opens inference and nothing else; the admin key
  opens the control API and an app key is refused there; a provisioning key can only create and
  end its own workloads, within its grant and a pool-wide daily cap. Only hashes are stored.
- **No unauthenticated listener off loopback**, and off loopback the router needs TLS.
- **No request can trigger a model download**, and only catalogued models are resolved.
- **The provider account credential never goes on a rented host, in a log, or to a browser.**
  A rented machine carries only the provider's instance-scoped credential, enough to end itself.
- **A dead-man timer on every rented machine** ends it if the pool goes silent.
- **The host agent speaks a closed list of verbs**: nothing it accepts is a command, a path or a
  URL, and the pool dials it, never the reverse.

The threat model, with what is deliberately out of scope, is in
[docs/threat-model.md](docs/threat-model.md).

## Install

There are no release wheels yet: install from source, with [uv](https://docs.astral.sh/uv/) and
Python 3.11 or newer.

```sh
git clone https://github.com/tpinchasi/GPM-Lite.git && cd GPM-Lite
uv sync --all-packages
uv run gpm --help
```

Three packages share the workspace: `gpm-server` (the router, the supervisor, the console and the
`gpm` command), `gpm-client` (the SDK an application depends on; its only dependency is `httpx`)
and `gpm-agent` (the optional host agent, which the pool also installs on machines it rents). An
application can install the client alone from the clone: `pip install ./client`.

## Quickstart

1. **Configure.** Start from the example and edit it:

   ```sh
   cp server/examples/pool.yaml pool.yaml
   ```

   It declares the pool's models, the catalog that maps each logical model name to the build each
   kind of host runs, the hosts you already have, and — once you want them — rented providers,
   limits and hosted APIs.

2. **Make keys.** Each is shown once; `gpm key create` writes its hash to the files `auth:`
   names in `pool.yaml`:

   ```sh
   uv run gpm key create --role app      # give this to an application
   uv run gpm key create --role admin    # keep this to yourself
   ```

3. **Run it.** `gpm serve` checks the file as it loads and refuses one that does not hold:

   ```sh
   uv run gpm serve -c pool.yaml         # the router (:8080) and the supervisor beside it
   ```

   Then, in another terminal:

   ```sh
   export GPM_API_KEY=gpma_...           # the app key from step 2
   uv run gpm status                     # what the pool sees
   export GPM_ADMIN_KEY=gpmx_...         # the admin key from step 2
   uv run gpm config plan -f pool.yaml   # later edits: what a change would do, then `config apply`
   ```

   The console is at http://127.0.0.1:8081/ui.

4. **Use it from an application.**

   ```python
   from gpm_client import PoolClient

   pool = PoolClient()                   # reads GPM_URL and GPM_API_KEY
   reply = pool.chat("my-model:7b", [{"role": "user", "content": "hello"}])
   print(reply.content, reply.served_model)
   ```

5. **Add rented capacity** when you are ready: provider credentials (typed into the console, or
   `VAST_API_KEY` / `RUNPOD_API_KEY` in the supervisor's environment — never in the file), limits
   first, then a lease (with `GPM_ADMIN_KEY` exported, as above):

   ```sh
   uv run gpm lease open --workers 4 --max-hours 2 --max-spend 5.00 --allow-rent
   uv run gpm down --all                 # the panic button: release everything rented
   ```

Step by step: [docs/quickstart.md](docs/quickstart.md) (a pool over machines you have, nothing
able to spend), then [docs/quickstart-renting.md](docs/quickstart-renting.md) (renting) and
[docs/hosted-apis.md](docs/hosted-apis.md) (hosted APIs).

## How it is built

The **router** (FastAPI) is the only thing an application talks to; the **supervisor** probes
hosts, rents and releases machines, and enforces the money rules. They are separate processes
sharing one SQLite database and never call each other: if the supervisor stops, the router keeps
serving from the last host table it published. Providers, engines and strategies are plug-ins
([docs/spec/plugin-interfaces.md](docs/spec/plugin-interfaces.md),
[docs/writing-a-plugin.md](docs/writing-a-plugin.md)).

## Tests

```sh
uv run pytest -n auto                 # the default suite: no GPU, no cloud account
uv run pytest -m simulation           # whole-pool scenarios against a moving market
uv run pytest -m integration          # opt-in: needs a local Ollama holding the models
```

Every default test runs against a fake provider and fake engines; nothing in it can spend money.

## Docs

| Doc | What it is |
|---|---|
| [docs/overview.md](docs/overview.md) | The concepts in one read: pool, hosts, workers, model set, routing, leases, the two processes |
| [docs/quickstart.md](docs/quickstart.md) | A pool over machines you already have — nothing able to spend |
| [docs/quickstart-renting.md](docs/quickstart-renting.md) | Adding rented capacity: accounts, limits first, the market, one host, then unattended |
| [docs/hosted-apis.md](docs/hosted-apis.md) | Hosted model APIs, their prices and the budget they are paid from |
| [docs/models-beyond-chat.md](docs/models-beyond-chat.md) | Speech to text, pictures in chat, embeddings and ranking: which engine serves what |
| [docs/several-engines.md](docs/several-engines.md) | Ollama and vLLM side by side |
| [docs/on-prem.md](docs/on-prem.md) | A pool over GPU servers you own |
| [client/README.md](client/README.md) | The client SDK, for application developers |
| [agent/README.md](agent/README.md) | The host agent |
| [docs/spec/](docs/spec/) | The specification: app contract, hosts and routing, supervisor, workloads, providers, host agent, plug-ins, console |
| [docs/decisions.md](docs/decisions.md) | The design decisions: what, why, what was rejected |
| [docs/threat-model.md](docs/threat-model.md) | Assets, actors, threats, mitigations, non-goals |
| [docs/simulation.md](docs/simulation.md) | The whole-pool simulation and what every run must hold to |
| [docs/lite/extension-points.md](docs/lite/extension-points.md) | The map for add-ons: where features outside the core plug in |

## Contributing and licence

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). Security reports go
privately through GitHub security advisories, never a public issue — see
[SECURITY.md](SECURITY.md). Apache-2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE).
