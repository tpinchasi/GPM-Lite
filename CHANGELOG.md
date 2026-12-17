# Changelog

The packages follow [semantic versioning](https://semver.org). Three things carry their own
version numbers and are reported at runtime, because other people's code depends on them:

| Versioned separately | Where it is reported |
|---|---|
| The **app contract** | `X-GPM-Contract` on every response, and `GET /pool/status` |
| The **control API** | `GET /pool/status` |
| Each **plug-in interface** | `interface_version` on the provider, engine and strategy protocols |

**Each package's version is raised in the same change that alters it** — a consumer cannot tell
what it has otherwise — and CI refuses a pull request that edits a package's source without
raising it. Add a line here in the same change.

## 0.1.0 — first public release

`gpm-server` 0.1.0, `gpm-agent` 0.1.0, `gpm-client` 0.1.0. Installed from source
(`uv sync --all-packages`); there are no release wheels yet.

**The pool**
- One endpoint and one key for applications, over the local machine, fixed remote machines
  (`http`, `https`, or an SSH tunnel), hosted model APIs, and GPUs rented on Vast.ai and RunPod.
- The router and the supervisor as separate processes sharing one SQLite database; strict
  routing priority (local, fixed remote, rented) with session affinity; workers per host; one
  model per host; catalog-only model resolution with `pinned` and `on_demand` residency.
- OpenAI's API (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`,
  `/v1/audio/transcriptions`, `/v1/rerank`) and Anthropic's (`/v1/messages`), each translated
  to the other where a host speaks only one.
- Engines: Ollama, vLLM and whisper.cpp, on NVIDIA and AMD cards, and Apple silicon for Ollama and
  whisper.cpp; hosted APIs: OpenAI-compatible, Anthropic and Gemini. Pictures as chat input.

**Money and safety**
- Leases as the only spending authority, each that may rent with a dollar cap; a margin per
  provider; charges reconciled from each provider's own reports.
- Renting, bidding, recovery from evictions and verified tear-down as configurable strategies;
  a dead-man timer on every rented machine using only the instance-scoped credential.
- App, admin, agent and provisioning keys, never interchangeable, stored as hashes.
- A pool-wide hosted budget metered by the router before every hosted request.
- TLS on the router and the control API, with certificates given in the file or at startup;
  no unauthenticated listener off loopback.

**Workloads**
- Workloads with their own key, lease, latency target and hosts, serving one to four models.
- Provisioning keys: a program creates, uses and ends its own workloads from the SDK within an
  operator's grant and a pool-wide daily cap — `WorkloadProvisioner(...).workload(...)`.
- Model profiles with their own engine, image and engine options; a model split across the
  cards of one machine; bursts paid from a workload's own budget; a run limit per model.

**The host agent** (`gpm-agent`)
- A closed list of verbs; reports what a machine is (cards, memory, drivers) and holds the
  pool's model on it.
- Installs, runs and upgrades Ollama, vLLM (from hash-locked sets) and whisper.cpp from their
  official sources, on macOS, Linux and Windows; starts with the machine.

**The client SDK** (`gpm-client`, depends on `httpx` only)
- An HTTP transport that waits and retries for capacity by default, usable under OpenAI's and
  Anthropic's own clients; `PoolClient`, `AsyncPoolClient` and `WorkloadProvisioner`.

**Operating**
- A console (static HTML/JS, no build step) and the `gpm` command: hosts, providers, the live
  market, leases, workloads, keys, configuration with a plan before apply, spending and stats.
- `deploy/gpm-deploy` installs a tagged release non-editable.
- A default test suite that needs no GPU and no cloud account, and a whole-pool simulation.
