# Specification — The Host Agent

> **Status: decided (D40). Built in the stages of §7.**

A small process, `gpm-agent`, that runs **on a host** the operator adds to a pool. It tells the
pool what the machine is, makes the machine hold the pool's model set, and applies the host's
settings. It exists because the engine's API cannot say what hardware it runs on, how much
memory or disk is free, or change how the engine itself is run — and those are exactly the
things an operator otherwise does by hand, per host, and gets wrong.

## 1. What changes, and what does not

Until now: *the pool verifies an engine someone else runs; it never configures it.* With an
agent on the host, the operator has **delegated that host to the pool**, and the rule becomes:

| Host | Who configures the engine |
|---|---|
| Rented — the pool created it | The pool, as before |
| Configured, **with an agent** | The pool, through the agent, within §4's limits |
| Configured, **without an agent** | The operator. The pool verifies and reports, as before |

An agent is **optional per host**. A pool with no agents behaves exactly as it does today.

Unchanged, and not negotiable: the agent is **never on the request path** (the router dials the
engine directly); **no request ever causes a download**; the agent never holds the provider
credential, the admin key or an app key; apps cannot see or reach it.

## 2. Shape

```
supervisor ──(the host's own transport: http on loopback · https + bearer · ssh tunnel)──► gpm-agent ──► engine
   desired state  ─────────────────────────────────────────────►
   ◄───────────────────────────────────────────  facts + actual state
```

- **The pool dials the agent; the agent never dials the pool.** It is reached exactly as the
  engine is — same transport types, same rules (no unauthenticated listener off loopback, TLS
  off loopback, or the supervised SSH forward). Any host whose engine the pool can reach has a
  reachable agent by the same path, so nothing new listens on the pool's side and no host needs
  a route *to* the pool.
- **Only the supervisor talks to it**, on its control pass. The router never does.
- **Level-triggered.** Each pass the supervisor sends the host's whole *desired state* and reads
  back *facts* and *actual state*. There is no event the agent can miss: an agent that was down,
  restarted or reinstalled converges on the next pass. "The console broadcasts configuration to
  the agents" is this: the console changes configuration through validate → plan → apply, and
  the supervisor's next pass carries it to every agent.
- **The agent is all but stateless about the pool.** It persists its own settings and a few
  things more, in an owner-only file per engine beside them (`<settings>.state.<engine>.json`,
  §2.1): which models *it* pinned — or it would forget
  across its own restart and never release them — which models *it* fetched, the only ones it
  ever deletes without an operator's act, once the pool's set no longer names them (§4, D289),
  and whether it has read NVIDIA cards on this machine — and, apart from that, AMD cards — so a
  look that cannot read them is told for a fault (§3, D289 (7), D302); that is the machine's,
  written alike in every engine's file.
  A remembered pin the engine has since dropped is forgotten, not re-asserted; a fetched model
  found gone from the disk is forgotten too. Desired state lives in the pool's configuration, the
  single source of truth, and is said again every pass.

## 2.1 Engines the agent knows

The agent carries a small class per engine, named by its own settings — it installs on hosts
without the pool's server package, so it cannot share the pool's adapters.

**One agent runs one engine, or several** (D214). Its settings say which, in one of two shapes:

- **One engine** — `engine: <name>`, that engine's settings beside the machine's. Every agent set
  up before, every agent on a machine the pool rents (always one engine, §9), and every agent
  `gpm-agent init` writes. Its defaults are what they always were — Ollama's own store
  (`~/.ollama/models`), the engine's usual address — so an agent of this shape needs no change and
  fetches nothing again. **A machine may run an agent per engine** — Ollama in one, whisper.cpp in
  another, each with its own settings file, key, port and start-up entry — as a first-class way to
  run, not a deprecated one: it keeps each engine's key, restarts and upgrades apart, and the pool
  each agent's facts say which machine it runs on (`machine_id`).
- **Several engines** — `engines: {<name>: {<that engine's settings>}, …}`, beside the machine's
  own. `engine: auto` (D161) chooses one engine as the agent starts, so it is never written with
  `engines:`, nor `auto` named under it.

```json
{
  "key_hash": "…", "agent_id": "…", "host": "127.0.0.1", "port": 8095,
  "min_free_disk_gb": 20, "allow_delete": true, "reserve_memory_gb": 6,
  "models_root": "~/gpm-agent-models",
  "engines": {
    "ollama":  { "install_engines": true },
    "vllm":    { "install_engines": true },
    "whisper-cpp": { "engine_url": "http://127.0.0.1:8178", "models_path": "~/whisper-models",
                     "engine_binary": "/opt/homebrew/bin/whisper-server" }
  }
}
```

| An engine's own — under its name | The machine's — at the top level, shared by every engine |
|---|---|
| `engine_url`, `models_path`, `restart_command`, `restart_timeout_s`, `engine_env_file`, `engine_binary`, `install_engines`; and, in the engines directory, the versions it installed | the key, the listener (`host`, `port`) and its TLS, `allow_insecure`, `min_free_disk_gb`, `allow_delete`, `heartbeat_file`, `engines_path`, `reserve_memory_gb` (one reserve and one budget for the machine, D215), `models_root`, `agent_id`, `hub_token_file` (the hub's token for every engine, D307) |

An engine's setting written at the top level beside `engines:` is refused, as is a name not in the
agent's own list (`ollama`, `vllm`, `whisper-cpp`) or a machine's
setting under an engine. Each engine's settings are checked as an agent of one engine's are — an
engine the agent starts on loopback, `install_engines` without the owner's own command, and so on —
each refusal naming the engine.

**Defaults under `engines:`, and only there.** An engine whose entry names no `engine_url` answers
on its band's first port (below). One that names no `models_path` keeps its models in
`<models_root>/<engine>` (`models_root` unset: `~/gpm-agent-models`) — but an Ollama the agent does
not start keeps Ollama's own store, which is where an Ollama its owner runs keeps them; an Ollama
the agent starts (`install_engines`) is started with `OLLAMA_MODELS` at its own directory. Two
engines never share a models directory, nor keep theirs inside another's, nor share an
`engine_env_file`: each would take the other's models, records or settings for its own.

**What an engine keeps is its own**: the pool's desired set for it, its state file, the task that
keeps its server running (§2.3), its installer and the versions it installed, the lock its
restarts take, its models path. **What the machine has is shared**: the key and the listener; the
disk floor, which holds because **one large write runs at a time on the machine** — a model's pull,
an engine's install, whichever engine's — each waiting for the one before and
finding the floor as it left it; the memory, with one reserve (D215); and the ports. A pull waits
its turn; a tag the pool drops from the set meanwhile is not pulled when the turn comes. An install
waits too, saying so (`working.step: waiting`, §2.3). **An agent of one
engine takes the turn for its pulls alone**, one at a time as ever: its install goes beside them,
as it always has. The turn keeps different engines off the disk at once,
and such an agent has no other — holding its install behind its own models would only make a
machine the pool rents bill longer before it serves. So that no stalled transfer holds a turn — or
a half-written file — for ever, on any agent
each ends as a failure once it has moved no further for five minutes: no byte of a file from the
hub, of an installer's own download (pip, fetching a locked set's wheels,
gives up sooner on its own); for Ollama's pull, no answer to it at all, or no more bytes and no new
step — Ollama sends the same line every 60 ms while its download does not move, and tries a stalled
part again for as long as it takes. Once every byte is there, Ollama reads the whole model back to check its digest,
saying nothing until it is done: that step has 30 seconds more for each gigabyte of the model, so
only a disk that has stopped answering outlasts it (stopped then, the check goes on in Ollama, which
may keep the model as one this agent never recorded fetching). What arrived of a file from the hub
is kept, and the next attempt resumes it.

**Ports, from one table with a fixed band per engine.** Each engine has a hundred ports: Ollama
11434–11533 (beginning at Ollama's own), vLLM 18000–18099, whisper.cpp 18100–18199 — clear of the
pool's (8080, 8081) and the agent's (8095) defaults, vLLM's own 8000 and the address `init` gives
whisper.cpp in an agent of one engine (8178). The servers an engine
starts above its own port — an Ollama server per card (§2.4), vLLM's process per model behind its
router (§2.2) — land in its band, from an engine on its band's first port. A port the machine's owner wrote is the owner's, and kept where it
is; refused only where it would collide: two engines on one port, an engine on the agent's own
port, an engine on a port in another of its engines' bands, or the agent listening in the band of
an engine it runs. An agent of one engine uses no band.

**Each engine's state file.** `<settings>.state.<engine>.json`, beside the settings, owner-only.
An agent from before kept one, `<settings>.state.json`; on the agent's first start it is carried
into its engine's — for an agent of `auto`, the engine it ran before — so no pin is forgotten and
no model it fetched is taken for someone else's. The engine's file is written whole — a draft,
flushed to the disk, renamed into place — before the old one is removed, so a stop at any step
leaves the old file, or both alike; a start that finds both alike finishes by removing the old.
The agent never writes the old file, so one found again beside its engine's, and different, was
written since by an agent from before — rolled back to, or still running: the engine's file is made
what both hold, every pin and fetched model either names (one the engine has since dropped, or gone
from the disk, is forgotten as ever) and each make's cards read where either read them (D302), then
the old removed, said in the log.
Settings that name several engines cannot say whose an old file is: such an agent refuses to start,
saying so, until its owner renames the file to its engine's (`<settings>.state.ollama.json`) or —
where that file is there already — starts the agent once with that engine alone, which merges the
two. An old file or an engine's that cannot be read is refused too, saying where it is. An agent
taken back below 0.57 reads no engine's file: it forgets its pins and fetched models until it is
upgraded again, when the old file it wrote meanwhile is merged in.

**Making agents of one engine into one.** Each engine moves with what it had: its `models_path`,
its `engine_url` (an engine the agent installed is known by its port, `<engines>/<engine>/<port>`),
its `engine_env_file` and `restart_command` — copied under its name. Left out, an engine takes the
defaults of `engines:`, which are not those of an agent of one engine: an Ollama the agent installed
would start on an empty store and pull every model again, and one it installed on another port
would be installed again. So an agent refuses to start where an engine names no `models_path`, its
state file holds models it pinned or fetched, and those were kept in another directory — until its
owner writes the old directory under its name, or the new one, to start afresh. Where they were
kept, the state file says: the agent writes the `models_path` it keeps them under with what the file
holds, and again as it starts, so the file names the directory its settings give now — that of an
agent of one engine whose owner moved its models included. Two names of one directory are one, as
the system finds them: through a link, or in another case where names ignore it (macOS, Windows). So
a restart, a reboot or a models directory deleted to free room is never refused. A file from before
that — carried over from an agent of one engine, or renamed by its owner — is refused only where the
directory it would now be given is not there, nor Ollama's own store. Two
agents set up by `gpm-agent init --install-engines`, for Ollama and whisper.cpp, become:

```json
"engines": {
  "ollama":      { "install_engines": true, "engine_url": "http://127.0.0.1:11434", "models_path": "~/.ollama/models" },
  "whisper-cpp": { "install_engines": true, "engine_url": "http://127.0.0.1:8178",  "models_path": "~/gpm-whisper-models" }
}
```

with the key of one of them (the pool's file names the one agent's key) and each engine's state file
renamed to `<settings>.state.<engine>.json` beside the one settings file. `gpm-agent merge` (D214
(8)) will write this; until it does, it is written by hand — and only for a pool that drives an
agent of several engines (§8).

**Its identity.** `gpm-agent init` mints an agent ID — 32 hex digits, not a secret — kept in its
settings and reported in its facts (`agent.id`), so a pool can tell two agents apart however it
reaches them. An agent set up before has none until `gpm-agent init --rotate`, which keeps an ID it
has and mints one it lacks.

| Engine | Fetching a model | Holding one |
|---|---|---|
| `ollama` | The engine's own pull, watched for progress — through the first server, where one runs per card (§2.4) | Loaded and pinned through the engine — on every server, where one runs per card (§2.4) |
| `vllm` | **The agent fetches it**, over plain HTTP from a model hub, into one directory per repository under the machine's models path (D90) | Nothing to do: the engine is started with its model and holds it for the life of the process |

**Every fetch from the hub** (vLLM's, whisper.cpp's) follows its redirects itself (D219 (6)): the machine's hub token, where its owner set
one — `HF_TOKEN` in the agent's environment, else the owner's `hub_token_file` (§2.3, D307) — goes
only to the hub's own host — the scheme, host and port of `HF_ENDPOINT` — never on a
redirect to another host, never from https to plain http, and at most 5 redirects are followed.

**A request whose caller goes stops on the machine too** (D312), not only at the pool's router,
which closes its connection (app contract §5 rule 1): the router on the machine closes its own to the
engine (§2.2), and the engine stops where it is. The engines the agent runs stop on a closed
connection by their own code, unchanged: Ollama, and the llama.cpp server
it runs, streaming or not; vLLM, streaming or not; whisper.cpp's server after the encoder window or
decoder step it is in, though not while it receives an upload or converts it. A load and its warm-up always run to their end.

For vLLM the agent reports **models on disk and models served as different sets**, because they
are: weights present with the engine not yet serving them is the state a vLLM host spends its
whole preparation in, and folding them into one number would hide it (D97):

- It **fetches while the engine is not running** — on a machine that has just booted vLLM has
  nothing to serve and answers nothing, and waiting for it would wait for ever.
- A model is **on disk only once every file has landed**: the fetch writes a completion marker
  last and removes it when it starts. A download cut short is a failure the next attempt
  resumes, never a finished model.
- A model on disk and not yet served is reported **`awaiting_restart`** — not a failed hold —
  unless its start is still on its way: a model whose engine process the launcher started is still
  running is reported in
  **`models_loading`** and is not awaiting a restart, so a pool that lost count — a supervisor
  restarted mid-start — does not ask for the start again (D160). A model whose process died after
  its start served is in `models_failed` as having exited after serving it.
- The engine is started by **`gpm-agent vllm-start`**, run by the machine's own restart script
  (never over the protocol) — or, on a machine whose agent installs vLLM, by the agent itself
  (§2.3, D159): **one model** (D94), one vLLM process on the engine port — or one per card
  behind the router (below). Several complete models on disk start the first, and the launcher
  says the rest were not started. The card's memory is
  `nvidia-smi`'s, the smallest card's; where it does not answer and the machine has nothing of
  NVIDIA's (its driver's file, a card of NVIDIA's on the PCI bus), the smallest of the AMD cards
  this machine was given, from the kernel's files as the facts read them (D302, D332: vLLM's
  ROCm image on a rented AMD machine). It stops what it started
  last time first, so starting again is a restart. Each start is marked in the engine's log, and a process that has exited
  without being reaped counts as gone. On a host the pool created, the pool asks
  for that restart once the model the host was bought for is on disk (§4), with the host's own
  numbers — its workers, its model, and the pool's context length, so vLLM is not started at the
  model's own.
- The model is given **its weights plus a cache reserve** of the card the driver
  reports; a model that needs more than nine tenths of the card is
  **refused before anything starts**, and the refusal is reported (D104). What
  was started is recorded beside the models directory, never in it (`<models>.gpm-state/`, with the
  process ids, logs and the router's map — D139); a process that has exited without ever
  serving its model is reported as that model's error, with the exception in its log that is
  the reason — never vLLM's closing `Engine core initialization failed. See root cause above.`,
  which only points at it — and the pool gives the host up saying so, never as "still
  preparing".
- It takes **named options** (`--option tool_calling`, `--option reasoning`, D100) from a closed
  list its command line enforces, and turns each into vLLM's flags per model, by the family in
  that model's own `config.json` — `gemma4` gets the `gemma4` parsers, `qwen3` the `hermes` tool
  parser and the `qwen3` reasoning parser. A family with no such option starts without it and
  the launcher says so; an unknown name is refused. The flags are written in the launcher and
  nowhere else, so the pool still sends no text that becomes part of a command (D41).
- **On a machine with several cards, the model runs once on each** (D107): a copy per card,
  pinned to it with `CUDA_VISIBLE_DEVICES`, planned against the smallest card, and given its share
  of the host's workers (`--max-num-seqs` divided by the copies, rounded up). The cards are those
  the machine's environment limits it to, or else every card the driver lists. The router is
  started whenever there is more than one process. Each copy writes its own
  log, and a copy that dies is reported with its card.
- **A model too large for one card is split across a group of them** (D114): with
  `GPM_VLLM_CARDS_PER_COPY` set to N (written by the agent from the pool's `cards_per_copy`), the
  model runs once per group of N cards as one process with `--tensor-parallel-size N`, pinned to
  the group (`CUDA_VISIBLE_DEVICES=0,1`), and each card is planned for a 1/N share of the
  model's weights plus its own cache reserve. Refused before anything starts: cards that do not
  make whole groups of N (or none listed), and a model whose attention heads — `num_attention_heads`
  in its `config.json`, or under `text_config` — do not divide by N. A dead copy names its cards.

A model that fails — to be fetched, held, or started — is tried again ever less often: 30 seconds,
then twice as long after each failure in a row, up to 10 minutes, for as long as the pool asks for
it (D163). Its entry says how many attempts in a row have failed (`attempts`) and when the next is
(`retry_in_s`), beside the error; a success forgets them. A cause put right meanwhile is found at
the next attempt, with nothing restarted. On Windows, a folder this user may not open adds how to
give it back: `icacls "<folder>" /reset /T` from a prompt run as administrator, or removing the
folder.

**The engine's own state** — process ids, start record, logs — is never kept in the models
directory (D139), so nothing of one host's engine reaches another through a copy of it.

Three rules the hub fetch keeps:

- **The pool names a repository, never a path.** The agent decides what that means and where it
  lands; a name that is not `owner/name` is refused, so nothing the pool can say escapes the
  models directory.
- **An HTTP client, not a command.** No CLI, no subprocess — the agent ships as a zipapp with
  `httpx` and must work in whatever image the engine came in. It also yields real byte counts
  for progress, and resumes a cut transfer with a range request rather than starting a 19 GB
  file again.
- **A hub credential is the machine's.** Read from the environment its owner started it in;
  never accepted from the pool, written to disk, or returned in any answer.

### whisper.cpp (D148)

An agent whose settings name `engine: whisper-cpp` manages a **`whisper-server`** — the version the
agent built or installed itself where its owner allows installs (§2.3,
`<engines>/whisper-cpp/<version>/bin/whisper-server`), or otherwise the program on the machine,
found on the agent's `PATH` or at `engine_binary` in its settings (an absolute path; refused
together with `install_engines`); the pool never sends a path or a command. Its engine URL is
`http://127.0.0.1:<port>` or `http://localhost:<port>` (8178 by default), and its models live in
`~/gpm-whisper-models` unless set.

- **Fetching.** *Put models* names one build: a file at the root of a hub repository
  (`owner/repo/file.bin`), which the agent checks against the repository's listing and fetches,
  alone, into its own directory `owner__repo__file.bin/` under the models directory — resumably,
  as every fetch is — refusing a name that leaves it (D40). Each part starts with a letter or
  digit, holds letters, digits, dots, dashes and underscores, never ends in `_` or holds `__`
  (so the directory's name reads back as the tag), and the file ends in `.bin`. A desired set
  naming more than one build is refused (`400 one_model_only`): the server serves one file.
- **Holding.** Only under `pinned` residency, which the pool requires of such a host. The agent
  starts the server with exactly
  `whisper-server -m <file> --host 127.0.0.1 --port <port> --inference-path /v1/audio/transcriptions --convert --tmp-dir <state>/tmp -l auto`
  (`-l auto` because its default language is English), in its own session, given only the list of
  the agent's environment variables §2.3 names — never a credential; its record and its log are in the agent's state
  directory beside the models directory (`<state>`), never inside it. **Every recording it is
  sent lands in `<state>/tmp`**, its working directory and `--tmp-dir`, where whisper.cpp writes
  it for `ffmpeg` and leaves one it could not convert behind: the state directory and that one
  are this user's alone (0700, a link refused for the second), and the agent empties it — of
  regular files, following no link — before every start and after every stop. A port another
  program already answers on is refused. A server that stopped, or a build that changed, is
  started again on the pool's next pass, and a failed start — an error from the system included,
  such as a state directory the agent may not write — is tried again only after a pause. A
  server whose build has left the set, or a set gone `on_demand`, is stopped. Stopping signals
  the server's whole process group (ends its process tree, on Windows), so a wrapper script's
  real server stops with it. The server
  outlives an agent restart and is recognised when the agent comes back by running exactly the
  argument list recorded for it (behind a script's interpreter, as the system runs one), looked
  at again on every pass.
- **Facts.** The program's version as its installation names it (1.9.2 has no version flag),
  where it was found, whether `ffmpeg` is present (`--convert` needs it: without it the server
  exits at start), the file on disk, whether `GET /` answers, the build loaded only when the
  agent's own server is running it and answers, and when it stopped, its exit code and the last
  line of its log naming an error — never a line it writes about a request, which carries the
  name a client gave its recording.

The agent starts it only with these fixed arguments — as it starts an engine it installed
(§2.3), and nothing else. One machine running Ollama and whisper.cpp runs both in one agent
(`engines:`, §2.1), or two agents, each with its own port and key.

### vLLM's audio extra and each model's length (D146)

On a vLLM host the agent checks, once per agent process and in the background — never delaying an
answer — that the interpreter named on the `vllm` command's `#!` line imports vLLM's audio extra
(`av`, `scipy.signal`, `soundfile`, `soxr`), run isolated (`-I`), as a fixed argument list. Its
facts say `engine.carries: ["audio-decoding"]` when it does, `carries: []` with `carries_detail`
(the import's last error line) when it does not, and neither while the answer is unknown. The pool
gives up a host whose image was chosen for carrying it and does not, with that reason.

The launcher starts each model with `--max-model-len` at the smaller of the pool's number and the
maximum vLLM derives from that model's own files — its configuration's text section, rotary
scaling, and for a model vLLM runs for pooling (a sentence-transformers model, or one whose
architecture ends `…ForSequenceClassification`, `…Model` and the like, never `…ForCausalLM`) with
absolute positions, its tokenizer's length — so Whisper starts at 448
beside a chat model at 8192. A model capped is in the facts: `engine.max_model_len_capped`,
`{model: {asked, applied}}`.

## 2.2 The router in front of the engine's copies

The agent's archive also carries a **router**: one endpoint on the machine in front of several
engine processes — a copy of the machine's model per card (D107), or one Ollama server per card
(D190) — while the pool dials one URL.

**It is not the agent.** It runs as a separate process on its own port, started by the machine's
own start-up, and carries inference traffic and nothing else. The agent's protocol stays a closed
list of verbs and the agent stays off the request path; they share an archive because that
archive is already on every host the pool creates.

| | |
|---|---|
| Routes by | The `X-GPM-Model` header the pool's router sets to the build it chose (D144), so an upload is routed without its form being parsed; without it (an older router), the JSON body's `model` field. Against a file the machine's start-up wrote mapping model to its upstream, or to one per copy — re-read as it changes |
| Forwards | `POST` on these paths only, each by its exact name: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/rerank` (D142). Any other path is `404 path_not_served` and reaches no engine — including the engines' routes that load or unload models and adapters |
| Between copies | The one with the fewest requests in flight from the router; a copy that refuses the connection is passed over for the next, since it never saw the request (D107) |
| Translates | **Nothing.** The request leaves as it arrived, byte for byte, with only the upstream chosen; the pool's `X-GPM-*` headers end here but `X-GPM-Run-Limit-S`, how long the request may run, which is the engine's to read and goes on to it (D324, gpm-agent 0.69.0); the engines here, vLLM and Ollama, do not read it |
| Streams | A JSON request as its `stream` field says; an upload's answer always, with the engine's status and type, since whether it streams is a field of the form |
| A caller that goes | Until the engine's answer begins — a whole answer awaited, or a stream whose engine sends its headers only at its end (an upload's transcript; Ollama's) — the wait is raced against the caller's connection, and a caller that closes it ends the request to the engine at once, its connection closed, so the engine sees its own caller go (D312); answered `499`, to no one. Once an answer streams, the stream's end on the caller's going closes it the same way — and a relayed answer ends its request to the engine however it ends, listening for its caller's close whatever ASGI version its server speaks (D322) |
| Waits | For an inference answer, **as long as its caller does** (D322): no read limit of its own, whole or streamed, nor on the wait for a free connection to an engine. Its caller, the pool's router, bounds its own read — the wait for a whole answer per model and host (D321), `pool.upstream_read_timeout_s` for a stream's silence — and closes its connection when it gives up, which ends the engine's request (the row above). Connecting to an engine and sending it the body: an hour each. What it asks an engine for itself — `/health`, `/metrics`, `/v1/models`, and in front of Ollama `/api/version`, `/api/tags`, `/api/ps` — 5 s, `/api/show` 30 s |
| Bounds | A body over 65 MB — above the most `pool.max_request_mb` may be (64 MB), with room for what the pool adds when it rebuilds an upload's form to name the build — is `413 request_too_large`: refused on its declared length before it is read, and counted while it is read |
| Errors | `{"error": {"message", "type"}}` in fixed words — never the model, header or path a caller sent, nor an exception's text, which go to its log: `path_not_served` and `model_not_found` (404), `request_too_large` (413), `upstream_unavailable` (502) |
| `/health` | 200 only when **every** engine behind it answers — every copy. A machine serving its model on one card of two is not one the pool can call ready |
| `/v1/models` | The model, once every copy answers |
| `/metrics` | Every engine's, labelled and concatenated — not summed, because a sum of cache fractions means nothing. The pool sums running and waiting across them and takes the fullest cache |

The pool names a model, in a header. It never names a port, a path or a command.

**In front of one Ollama server per card** (`proxy --engine ollama`, D190) the upstreams are whole
Ollama servers, each serving every model on the machine's disk, listed in the file whoever started
them wrote (`copies.json`, §2.4) — loopback URLs only. It differs from the above in these:

| | |
|---|---|
| Routes | To the server with the fewest requests in flight, whatever model a request names; one refusing the connection is passed over |
| Forwards | `POST` on `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses` and `/v1/messages` only, each by its exact name, every answer relayed as it comes. Never Ollama's `/api/pull`, `/api/delete`, `/api/create`, `/api/copy`, `/api/push` or `/api/blobs/…`: `404 path_not_served` |
| Answers itself | `GET /api/version` and `/` and `/health` only when every server answers, else `503` naming the card that did not; `GET /api/tags` and `/api/ps` with the models **every** server lists, each `/api/ps` entry as the server with the least of it on its card lists it (D192); `POST /api/show` from the first server, its body bounded at 64 KB |

## 2.3 Installing and running engines on the owner's machine (S9, D150–D154)

On a machine its owner gives it — `install_engines: true` in the agent's own settings, which
`gpm-agent init --install-engines` writes and the pool cannot change — the agent installs the
engine it manages (Ollama, whisper.cpp, and on Linux with an NVIDIA card vLLM), runs it, and keeps
it at the version the pool asks for. Hosts the pool rents run the engine their image carries.

**It runs the engine itself**, as it runs whisper.cpp's server (D148): `ollama serve` on
loopback at the engine URL's port — or, on a machine with more than one NVIDIA card, one per card
behind the router (§2.4) — with the models directory and the pool's numbers (workers,
models held, context) as its environment, built here from integers. A restart or new settings
need no command from the owner. An engine on the port that the agent did not start is reported
(`engine.foreign`) and left alone: the agent never stops a program it did not start, so a
machine moving to an agent-run engine has its own copy quit first by its owner. Its own server is
known after an agent restart, and stopped, as whisper.cpp's is: by running exactly the argument
list recorded for it, on the port recorded for it (another agent's `ollama serve` on another port
runs the same command, and is not it), looked at again on every pass and afresh whenever the
agent decides whether to start it, and with its whole process group (process tree, on Windows).
On Windows, where a process number goes to the next program at once, the time Windows says the
process was created is recorded at its start and compared, in one call, instead of reading its
command line through PowerShell. A look that could not be made — a command that failed or ran out
of time — is no answer: the last one stands, and a server that cannot be looked at is neither
signalled nor forgotten. Why it stopped is its exit code and the last line of its log naming an
error, never a line about a request. The log begins afresh at every start; the one before is kept
beside it (`ollama.log.1`, likewise `whisper-server.log.1`), its last 20 MB at most.

**Its environment is a list, never everything less a few.** A program the agent starts — Ollama,
whisper.cpp's server and its `--help` check, the build's `cmake`, pip, and the build's looks at
`xcode-select` and `nvidia-smi`, and the check whether a vLLM version's interpreter imports its
audio extra — is given of the agent's own environment only `PATH`, `HOME`, `USER`, `LOGNAME`,
`SHELL`, `LANG`, `LC_*`, `TMPDIR`, `TMP`, `TEMP` and `TZ` (on Windows also `SystemRoot`,
`SystemDrive`, `windir`, `LOCALAPPDATA`, `APPDATA`, `USERPROFILE`, `ProgramData`, `PATHEXT`,
`COMSPEC`, `NUMBER_OF_PROCESSORS` and `PROCESSOR_ARCHITECTURE`, in any case), and the cards' own
settings — `CUDA_*`, `NVIDIA_*`, `HIP_*`, `ROCM_*`, `ROCR_*`, `HSA_*`, `GPU_*` — as the owner set them; then
what the agent writes itself: the address, the models directory and the pool's numbers. So no
credential the agent was started with — a provider's key, a token — reaches a program it
downloaded, and no `OLLAMA_*` setting reaches Ollama but the ones the agent writes. A proxy in the
environment does not reach pip or the Ollama server either. On Windows the commands the agent runs to manage its engine — `taskkill`, PowerShell, a
build or a check — open no console window: at logon it runs under `pythonw.exe`, which has none.

**Where it fetches from** is the public sources — the model hub, PyPI and GitHub's releases API —
never the pool's word. The agent's settings name no mirror, CA file or proxy (such a setting is
refused as unknown); only the machine owner's environment can point a fetch elsewhere
(`HF_ENDPOINT`, `GPM_PYPI_INDEX`, `GPM_GITHUB_API`, below). No verb carries a source.

**The hub's token** (D307) is the machine owner's, never the pool's: `HF_TOKEN` (or
`HUGGING_FACE_HUB_TOKEN`) in the agent's environment, else the first line, stripped, of the file
the machine's setting `hub_token_file` names — an absolute path (`~` expanded), or the settings do
not load; unset, there is no file. The environment wins. The file is read at each use — each
request to the hub's own host in a listing or a fetch — so a token rotated in it is used without a restart; and once as the agent starts,
to say what is wrong with it. A file that does not exist, is not a regular file (a pipe or a
device is never read, nor waited on) or cannot be read, or whose first line is empty or not one word of visible
ASCII, gives no token: said once in the log while it lasts, naming the path and never what it
holds, and a `401` or `403` from the hub's own host then says *needs HF_TOKEN in this machine's
environment, or a readable hub_token_file in the agent's settings* (where a token was sent, that it
was refused: expired, or its account not granted the repository). A file other users of the
machine can read or change (on Windows: one outside the profile) is used, and said once in the
log, with `chmod 600`. Its
token is never put into the agent's environment — so no program the agent starts could inherit it
— never logged, in the facts or any answer, or on a command line, and is sent only where
`HF_TOKEN` is (§2.1, "Every fetch from the hub"). It serves every engine whose agent fetches from
the hub — vLLM and whisper.cpp — and is on no verb.

**Where from** (D152) — only the engine's official repository, through a table inside the agent:

| | macOS | Linux | Windows |
|---|---|---|---|
| Ollama | `ollama-darwin.tgz`, signed by team `3MU9H2V9Y9` | `ollama-linux-<arch>.tar.zst`, with `-rocm` on AMD | `ollama-windows-<arch>.zip`, with `-rocm` on AMD |
| whisper.cpp | Built from the tag's source: static, Metal | Built from the tag's source: static, CUDA where `nvcc` is, else CPU | The release's archive: CUDA 12.4 or 11.8 by the driver, else BLAS |
| vLLM (D157, D158) | — (Ollama under `auto`) | PyPI's wheels from the version's locked set, NVIDIA cards of compute capability 7.5 or higher | — (Ollama under `auto`) |
| ffmpeg | Homebrew, at `init` | apt or dnf, at `init` | winget, at `init` |

Every file is checked against its release's published digest; on macOS, every Mach-O program
and library — thin or universal, 32 or 64 bits — is also checked against one code requirement,
`codesign --verify --strict -R='anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6]
exists and certificate leaf[field.1.2.840.113635.100.6.1.13] exists and certificate
leaf[subject.OU] = "3MU9H2V9Y9"'`: a Developer ID Application certificate of the pinned team,
through Apple's Developer ID intermediate, anchored at Apple's root. Its exit code is the whole
answer — no output is read, so nothing a file's name prints can pass for a team — and the team is
taken only from the agent's table, in its own form (ten capitals and digits). An ad-hoc signature,
a certificate anyone made, and Apple's own programs all fail it. Archives unpack only into their
own directory (no absolute paths, `..`, links out, or control characters in a name); no install
script runs.

**Never past the owner's free-disk floor.** Before anything of a version is fetched, it must fit on
the engines' volume and leave `min_free_disk_gb` free: an archive counts four times its size —
itself, kept until the version is whole, and what it unpacks to, up to three times it — and a build
from source 2 GB, an estimate (its source, its build tree, about a gigabyte for CUDA's kernels, and
cmake from PyPI). Otherwise the version is refused, `error` saying the sizes. A version that could
not be fetched or staged — for room, a cut download, a check that failed — is tried again after
five minutes, then twice as long after each failure in a row of the same version asked for, up to
six hours; once one is staged, or another version is asked for, the wait starts again from five
minutes. A source build reads the tag's commit from the repository and fetches the archive of that
commit, with `cmake` from PyPI's official wheels where the machine has none, at low priority.

**Versions side by side** (D153). Each version lives in its own directory under the engines
directory — `~/Library/Application Support/gpm/engines/<engine>/<port>/<version>` on macOS,
`~/.local/share/gpm/engines/…` on Linux, `%LOCALAPPDATA%\gpm\engines\…` on Windows — beside the
agent's record of which is running, which is staged and which came before, and of the server it
started. By engine and by the engine URL's port, so two agents on one machine (two Ollamas, or two whisper.cpp
servers, one build each), or two engines of one agent, never share a record nor remove a version the other runs. The running
version and the previous one are kept; older ones are removed — in a thread, so the agent keeps
answering while gigabytes go. *Set engine version* names the version wanted; the agent resolves
`latest` from the repository at most every six hours, stages a newer version in the background
while the engine keeps serving, and switches only when asked to. One request is looked at at a
time, so two at once never start two jobs. Asked again without a switch while its job is in
hand, it answers with where the versions stand (`working` saying the step) and starts nothing: the
pool asks `latest` on every pass while a rented machine's engine installs (D304). Switching stops the running server, starts the staged
one and waits for it to answer; a server that does not answer is stopped and the previous started
again, at once. A server that cannot be stopped — an error from the system — is a switch that did
not happen: said in `error`, the new version left staged, and the one before started again if it
stopped after all; a restart that cannot stop it says so too. A restart takes the version to start
only once nothing else can start or stop the server, so one that waited for a switch starts what
the switch left running.

**Forward, and back one step** (T35). A version older than the one running is refused — `409
older_than_running`, the reason also in `error` — unless it is the previous one, which is a
rollback. A `latest` older than the one running (a release withdrawn, or a version asked for by
name that is newer) is ignored, and `error` says so. Versions are compared by their numbers, part
by part (`0.9.0` before `0.10.0`), a pre-release before its release.

**whisper.cpp's build** (macOS, Linux) runs `cmake` configure and `cmake --build … --target
whisper-server -j <half the cores>` at low priority (`nice -n 10`), logging to
`<engines>/whisper-cpp/logs/build.log`, in a work directory removed afterwards; the program must
then answer `--help`. `cmake` is the machine's, or 4.4.4 from PyPI in a private environment under
`<engines>/.tools/`, installed with `--require-hashes`. A compiler is required — Xcode's
command-line tools, or `c++` and `make` — and its absence refuses the version, naming `gpm-agent
prerequisites`, before anything is fetched. Switching whisper.cpp keeps the model file it was
serving and starts the new program with it, with the same arguments and uploads directory
(§2.1), emptied as the server stops and before it starts; with no file held yet, the check is
`--help`.

**vLLM** (Linux with an NVIDIA card, D157–D159) is a private Python environment per version, made
with the agent's own interpreter (Python 3.11–3.14, not a free-threaded build: every set's wheels
are built for the regular ABI, so a free-threaded `3.13t` has none) under
`<engines>/vllm/<port>/<version>/`, filled only from that version's **locked set**: a list GPM's
release generates and the agent carries — every wheel, `vllm`'s and each dependency's, `torch` and
CUDA's libraries among them, with its sha256 — one wheel to a pin, the one pip takes there — for
each supported Python minor version and processor, with the audio extra, the oldest glibc its
wheels are published for, and the least NVIDIA driver the set's CUDA needs (`tools/vllm-lock`, run
by GPM's release). It is installed with `pip install --require-hashes --only-binary :all: --no-deps
--isolated --no-cache-dir` from PyPI, at low priority, with `PIP_CONFIG_FILE` naming the null
device — `--isolated` still reads the machine's `pip.conf` and the environment's own — so no source
distribution is built and no file differs from the one recorded; `GPM_PYPI_INDEX` names another index, or a directory of wheels. An address with a user name or password in it is
refused, since pip's arguments are written to the install log. A directory must hold only the set's
own wheels: pip chooses among a directory's files by their tags before it checks a digest (from an
index, only among the files whose digest a pin names). `latest` is the newest vLLM the agent has a
set for. A version is kept only if its own `vllm --version` answers with the version and its
program's first line names the interpreter of the environment where it will live (paths taken
absolute, with no `..`, as Python names its interpreter); every set carries the audio extra, and
whether it imports is asked of the running version's program and said in the facts (§2.1, D146);
its programs are pointed at the version's directory before it is renamed into place. The free-disk
floor counts a version as four times its set's wheels: pip holds every wheel in its work directory
while it installs them, beside the environment they make and the `.pyc` it compiles — about 3.2
times at vLLM 0.32.0. A work directory left by an install stopped half-way is removed before the
room is asked for. It is refused, saying why, before anything is fetched, on anything but Linux on
x86_64 or aarch64 with the set's glibc, an NVIDIA card of compute capability 7.5 or higher and the
set's driver. **vLLM for AMD's cards is not installed** (D332): vLLM publishes its ROCm build
only on an index of its own, for one Python and with each card family's PyTorch in a package of its
own, and that index states no digest a locked set could check a file by. A machine whose cards are
AMD's alone — read from the kernel's files where `nvidia-smi` does not answer, with nothing of
NVIDIA's there: no driver's file, no card of NVIDIA's on the PCI bus — is refused in words
of its own, saying what serves its cards instead (vLLM's ROCm build run by its owner, with
`install_engines` off; or AMD machines rented, which start from vLLM's own ROCm image), and with
no pointer to `gpm-agent prerequisites`, whose needs are NVIDIA's. **The agent runs it** (D159): `gpm-agent vllm-start` with `--vllm` naming that
version's program — accepted only as an absolute path to a file named `vllm` inside the agent's
engines directory, links followed, which `--engines-dir` names — run as a program of its own
(`python -m gpm_agent.cli`), never imported by the agent that answers the pool (D63): the agent's
command line, which `serve` runs too, imports the launcher only for its own verbs, whose arguments
the launcher reads itself. It is started with the models the host holds, once every one is on disk
(§2.1's fetch) — never one on disk the pool no longer asks for, which would take its share of the
card; until then, or until the pool has said which, with what it ran last time and still holds,
while every one of those still is. The agent names them to the launcher in a file in its own engine
directory, `--models-from <engines>/vllm/<port>/models.json`: a JSON list of model repository ids,
each checked by the launcher as the fetch checks one (`owner/name` in letters, digits, dots, dashes
and underscores), any other content refusing the start; without the option — a rented host's
restart script — the launcher starts every complete model on disk, as before. It is started again
whenever that set changes (a model held that has landed, one no longer held, or one deleted), and
when every engine of a start that served has died while its router lives on; and stopped to switch
versions, by `gpm-agent vllm-stop`. The launcher, and the agent looking at what it started, know a
process only by the exact argument list the launcher starts it with, for this models directory — an
engine `<vllm> serve <a model directory in it>` or the router `proxy --upstreams <its map in the
launcher's state directory>` — and, on Linux,
only within the boot of the machine the launcher recorded (`/proc/sys/kernel/random/boot_id`): a
number recorded under another boot is never signalled, nor taken for running. Each is stopped with
its whole process group — vLLM's own workers are in it — and, once made to end, waited for up to 15
seconds until every process of the group has gone (one nobody reaps counting as gone), so the next
start does not size its cache from memory still held. The pool's numbers reach it as the
environment the launcher reads (`GPM_VLLM_*`), stored in the engine's directory as Ollama's are. A
start that began and in which a model does not serve is that model's failure, said for it
(`models_failed`, and in the answer to a restart), never the version's — whether the launcher
refused the set (it does not fit the card, or cannot be split as asked), started none of it, the
model's process exited, or the wait to serve ran out (30 minutes), after which its processes are
left running, since they may yet serve: the version answered its own `vllm --version` when it was
installed, and a model too large for the card and a version that cannot run on it look the same, of
which only the first is common. Where nothing served, the same models are not started again by that
version until they change or it is stopped or restarted. Only a start that could not begin is the
version's: its program missing, the launcher refusing `--vllm`, a record that cannot be written,
something else on the port. An upgrade that serves nothing is rolled back by the pool's check after
the switch ([supervisor.md](supervisor.md) §3.1). It runs, holding its share of the card, for as
long as the machine is in the pool and in service: taken out of service, its agent stops it once no
request is on it, and its keeper starts it again only once the pool returns the host — not after an
agent restart meanwhile, which would otherwise start what ran before (§4, D306). A vLLM the machine's
owner runs cannot be stopped by the agent, which says so.

**Known limits of vLLM run by the agent.** A restart because a model is no longer held, or was
deleted, stops the vLLM serving the others at once: the agent starts it again as soon as every
model held is on disk, with none of the drain an upgrade has, so requests in flight on the models
it keeps are cut off. Changing an agent's `engine` from `vllm` to another named engine leaves the
vLLM it started running — only an agent of `auto` hands over the engine it ran before; its owner
stops it with `gpm-agent vllm-stop --models-dir <models>`. A start cancelled while the launcher
runs (the agent stopped mid-start) can leave engines it had started but not yet recorded; nothing
stops them until the machine restarts or its owner does. Where `/proc` is mounted with `hidepid`, a
number from the launcher's record that has gone to another user's process within the same boot
cannot be looked at: the stop is refused, saying so, a switch is reported as not stopped, and an
`auto` agent's hand-over waits on it until that process ends or the machine restarts. Every NVIDIA
card the machine has must be one vLLM runs on: a card below compute capability 7.5 (8.0 under
`auto`) refuses the machine — under `auto`, chooses Ollama — even where its owner keeps that card
from vLLM with `CUDA_VISIBLE_DEVICES`.

**An engine of `auto`** (D161) is chosen by the agent each time it starts, from the machine alone:
vLLM on Linux on x86_64 or aarch64 with an NVIDIA card of compute capability 8.0 or higher (Ampere
onward, where the BF16, FP8 and FP4 builds catalogs carry for vLLM run) the locked set's driver, a
glibc at least the newest set's (RHEL 8's 2.28 is below vLLM 0.34.0's 2.31), and an interpreter the
agent carries a set for, named as the installer names it (a free-threaded `3.13t` has none); Ollama
anywhere else, a Turing card included — on a machine of AMD's cards alone, saying why the agent
installs no vLLM for them (D332). Where an NVIDIA driver is installed (`nvidia-smi` on the
PATH, or `/proc/driver/nvidia/version`) and its cards could not be read as the agent started — none
listed, or one without its compute capability or driver's version — it asks again, for up to 60
seconds in all; still unread, it keeps the engine recorded in `choice.json` at its last start, and
with none chooses Ollama, saying which and why in `engine.choice.reasons`. The facts say which, and
each reason against vLLM, under `engine.choice` (`{engine, reasons}`); the pool takes the host's
engine from them, and judges each model's build against the card as it does for any host. The
choice is recorded beside the engines (`auto/<port>/choice.json`); where it differs from the last,
the engine this agent started under the other choice is stopped by its own record before the chosen
one starts — never one it did not start — and asked again on each look until it is. Both engines
share the one models path, Ollama's by default: vLLM counts only directories its fetch marked
complete, so neither reads the other's files.

The **first** version is started as soon as it is staged — nothing runs to drain. A version that
fails to start is switched away from at once and not staged again by `latest` until a newer one is
released; one named explicitly is refused. Files come through the repository's API (`GPM_GITHUB_API` names another; a `GITHUB_TOKEN` in the machine's environment is sent only to it), and a
cut download resumes. Linux's `.tar.zst` archives need Python 3.14 or the `zstandard` package.
`install_engines` excludes `restart_command` and `engine_env_file` — the agent runs the engine — and
needs a loopback engine URL with a port; `engines_path` moves the engines directory, and
`min_free_disk_gb` is the floor installs keep as pulls do.

**Facts** add, under `engine.install`: `allowed`, `engine`, `running`, `staged`, `previous`,
`latest` and `latest_checked_at`, `wanted`, `working` (`{step, version, done, total}` while
resolving, waiting its turn at the disk, downloading, verifying, unpacking, building or switching), `error`, `signature`
(`checked` or `not checked`), and `switch_bound_s`: the longest, in seconds, one switch or start of
the engine may take from its beginning until it has an outcome, sized for a switch that fails — the
version stopped, started and waited for, then stopped again and the one before started and waited
for — 2 × (stop + launch + serve) for vLLM (4340 s), and the same shape from Ollama's and
whisper.cpp's own stop grace and two-minute wait (whisper.cpp 335 s; 815 s on Windows, where
`taskkill` may take its whole two minutes); for Ollama with its stop in three steps — the router,
the servers per card, the one server — a start's own stop, and the one server's own wait where the servers per card did not start (§2.4:
867 s; 3027 s on Windows); `null` where installs are not allowed; and `engine.foreign` when an
engine the agent did not start holds its port.

**Running across reboots** (D154): `gpm-agent init --start-at-login` — or `gpm-agent startup
add|remove|status` for an agent already set up — makes the agent start with the machine, running
`<its interpreter> -I -m gpm_agent.cli --config <settings> serve` — on macOS and Linux with only
the owner's `PATH` copied; on Windows with `pythonw.exe` and `--log-file`, in the logon session's
own environment, where the engines it starts and the programs it reads facts with (`nvidia-smi`)
are given no console window. **An agent started with the machine is given only `PATH`** by the
definition written for it on macOS and Linux — so no credential of the owner's is ever written
there — and on Windows no variable a shell's profile sets: no `HF_TOKEN` exported in a shell
reaches it, nor an `HF_ENDPOINT` or a proxy: it fetches from the public sources (above). A
gated repository then needs `hub_token_file` in its settings (D307, above) — for
example the hub CLI's own token file, `~/.cache/huggingface/token` by default, which
`hf auth login` writes owner-only:

| | Where | How |
|---|---|---|
| macOS | `~/Library/LaunchAgents/<name>.plist` | `launchctl bootstrap gui/<uid>`; `RunAtLoad`, kept alive after a failure, `ProcessType=Interactive` |
| Linux | `~/.config/systemd/user/<name>.service` | `systemctl --user enable` and `restart`; `Restart=on-failure`, `KillMode=process` (engines outlive an agent restart); lingering checked, and enabled with `sudo` only under `--admin` at a terminal |
| Windows | a task definition beside the settings | `schtasks /Create /XML` at logon for this user: no time limit, runs on battery, restarted after a failure |

`<name>` follows the settings file, so two agents on one machine get two entries. Nothing else
holding that name is replaced or stopped — each refused before anything is written: a definition
for other settings; a launchd job by that label loaded from another file (`launchctl print` names
the file); a unit by that name that `systemctl --user show -p FragmentPath` finds in another
directory of the user search path, which ours would take the place of; a task Task Scheduler
holds for other settings. A task's settings file is read back from Task Scheduler itself
(`schtasks /Query /XML`), never from the definition beside the settings: its description names
the file, with a digest of it that survives the console's code page. macOS and Windows start it
at login, so an unattended machine logs its owner in automatically.

`add` says the agent was *started*, and `startup status` whether it answers on its port; when
something already answers there before one is set up — a `gpm-agent serve` started by hand — it
says so, since the agent started with the machine cannot listen until that one stops.
`init --rotate` starts again an agent set up to start with the machine, so the new key takes at
once. `startup remove` stops the agent and not its engine servers, which outlive it as they
outlive any restart of it (D148), and says so: they serve until the machine restarts or the owner
ends them.

A start from `uvx`'s cache is refused — a `CACHEDIR.TAG` *above* the agent's environment; uv tags
every environment it makes, the lasting one `uv tool install` makes too, so the environment's own
directory (the one with `pyvenv.cfg`) is passed over: install it with `uv tool install gpm-agent`.
`init --prerequisites` (or `gpm-agent prerequisites`) installs what the engine needs and is missing
— ffmpeg, and for whisper.cpp's build on Linux `c++`, `make` and `cmake` (with `python3-venv` on
apt, for cmake from PyPI); for vLLM, Python's `venv` for the agent's own interpreter
(`python3.<minor>-venv` on apt, looked at again once installed; dnf's Python carries it), and it
says, never installs, what only the owner or a release can change: a locked set for the agent's
Python, glibc at the newest set's floor, every NVIDIA card at compute capability 7.5 or higher, and
the driver at the set's floor — every reason the installer refuses a version for — and on a Mac
nothing — with
administrator rights only under `--admin` at a terminal, and otherwise prints the exact commands;
`init` then ends non-zero while anything is still needed. The agent never asks for elevation
itself, and does not update itself.

**The Ollama the agent runs never reaches Ollama's cloud** (D168): it is started with
`OLLAMA_NO_CLOUD=1`, so a model the pool asks for is always one on this machine's disk, never a
`:cloud` tag billed to an account the pool cannot see. A desired set naming a `:cloud` or `-cloud`
tag is refused (`400 cloud_tag`), and the facts never list one — an Ollama the owner runs signed in
lists them beside its own (with Ollama's `remote_host` / `remote_model` mark), and none is on this
machine. Ollama's cloud is a hosted API (hosts-routing-capacity §1.2).

**On Windows** a file's permission bits mean nothing to Python and the standard library reads no
access control list, so the agent trusts a file by where it lives: its settings file, and the
programs they name for it to run (`engine_binary`, `engines_path`), must lie under the user's
profile (`%USERPROFILE%`, or `%LOCALAPPDATA%` where it is moved), links followed. Anything
elsewhere is refused with the reason: a folder made at a drive's root inherits a rule letting every
signed-in user change what is in it, and so what the agent runs as its owner. The folders the agent
makes for itself — its engines, their versions, logs and state — are made by that same rule: under
the profile, inheriting its permissions, never with `mode=0o700`, which since Python 3.12.4 gives a
folder an owner-only access list whose owner, for an agent run elevated, is the Administrators
group, leaving it unreadable to the same user afterwards (D163). An agent run with administrator
rights says so as it starts.

## 2.4 One Ollama server per card (D190–D192, D329)

On a machine with more than one NVIDIA card, or more than one AMD card of one product, Ollama runs
**once per card**: `ollama serve` pinned to its card — NVIDIA's with `CUDA_VISIBLE_DEVICES`, AMD's
with `ROCR_VISIBLE_DEVICES`, the variable Ollama pins its ROCm runner by on Linux — on its own
loopback port — the engine port plus one, plus two, and so on — with the router (§2.2,
`--engine ollama`) on the engine's port in front of them.

- **Which cards.** Those `nvidia-smi` lists, or those the environment limits the machine to
  (`CUDA_VISIBLE_DEVICES`). Where it lists none, AMD's cards the facts list (§3), on Linux: each
  pinned by its ROCm UUID (`GPU-` and the 16 hex digits of its compute node's `unique_id`), or,
  where its `unique_id` is 0, by its place in the ROCm runtime's own numbering — read from the
  kernel's compute nodes (`/sys/class/kfd/kfd/topology/nodes/<n>`, in the order of `n`) as the
  runtime reads it: processor nodes (`gpu_id` 0) left out; a card whose render node
  (`/dev/dri/renderD<drm_render_minor>`) the agent was not given — not there, or its opening
  refused with `EPERM`, as a container's device rules refuse it; the agent opens it for reading
  and writing, as ROCm does, and closes it at once — left out before anything is numbered; each node left with compute units
  numbered 0, 1, …, in that order; and each matched to
  a card of the facts by its `domain` and `location_id` (bus, slot and function packed as
  `bus << 8 | slot << 3 | function`). The servers are started in that order; a listed card with no
  compute node is one ROCm does not compute on, and gets none. A machine with any NVIDIA card is
  planned on NVIDIA's alone.
- **AMD's cards stay under one server**, saying why:
  - where the cards listed are not all one product (one PCI device id, every card's read): a
    processor's own graphics is listed as a card (§3) and is never given a server of its own —
    Ollama leaves most such graphics out, and its server would serve from the processor. The pool
    judges a rented machine's cards the same way;
  - where the servers' environment already sets `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`,
    `GPU_DEVICE_ORDINAL` or `CUDA_VISIBLE_DEVICES`: each narrows the cards ROCm shows, and a pin
    per card would undo the machine owner's choice;
  - where the numbering cannot be told for certain: a compute node at no listed card's address (a
    partition of a card after the first, whose address the kernel offsets by its number), a card
    with two nodes, a node's files unread, a render node that cannot be opened for any reason but
    `EPERM`, a processor's node with compute units of its own.
- None where neither maker's card is listed — an Apple-silicon Mac, the processor alone — and then,
  as on one card or more than 16, the one server as before.
- **Only where the models fit one card** (D191): the models held — the pool's set, on a machine the
  agent runs Ollama on (before the pool has said, every model in the store, and with none there the
  one server until it is told); every model on disk, on one the pool rents — as far as they are on disk,
  each its weights and a tenth plus a 3 GiB cache reserve, within nine tenths of the smallest card
  (vLLM's arithmetic, D104) — NVIDIA's memory as `nvidia-smi` says it, AMD's as the facts do
  (`memory_bytes`). Sizes come from Ollama's own manifests in the store. Otherwise the one server
  spans every card, and Ollama spreads a model too large for one across them itself.
- **One store.** Every server is given the same `OLLAMA_MODELS`. A model is pulled once, through the
  first server, which the agent dials directly (the router forwards no pull), and deleted through it;
  only the first prunes the store as it starts (`OLLAMA_NOPRUNE=1` on the others).
- **Each server's numbers.** The pool's `OLLAMA_NUM_PARALLEL` divided between the servers, rounded
  up; the rest as the one server's.
- **Held on each** (D192). Pinned: loaded with `keep_alive: -1` on every server, so the machine holds
  a model once all do — a server that lost one is pinned again on the next pass. Released only on
  the servers that hold it now. Under `on_demand`, each server loads a model on its first request and
  unloads it by its own keep-alive.
- **Recorded beside the models directory**, never in it: `<models>.gpm-state/ollama-<port>/` holds
  `copies.json` — the cards, each as it is pinned (an index, or an AMD card's UUID), a loopback URL
  each, and why this layout (`servers` empty where a choice
  was made against them) — and each server's and the router's record and log (`card-N/`, `router/`).
- **Facts** add `engine.layout` (`cards`, `servers`, `why`, `running`), `engine.copies` (each server: its
  card, whether it answers, what it holds) and `engine.models_loaded_anywhere`.
- **Trusted only while the router runs.** The record is on disk and can outlive the processes (a
  machine started again by its provider, D106): the agent dials the servers it lists only while the
  router it records is running — its process alive, running exactly its recorded command line —
  and says `running: false` otherwise. The one server's start removes the record.
- **Servers per card that do not start** — a card's port taken (asked by binding it), one that exits
  or does not answer in time — are stopped and the one server started instead, with a wait of its
  own, `why` saying so; that plan is not tried again until the cards or the models change.

**Who starts them.** Where the agent runs Ollama (§2.3), its own runner does, and starts them again
in the other layout when the models it holds stop or start fitting one card — never before the pool
has said what it holds, after the agent starts. On a machine the pool
rents, the pool's restart script runs **`gpm-agent ollama-start --port <port> --pinned`** from the
agent's archive (its verbs are the script's, never the protocol's: no verb is added, D40) where the
archive is there and `nvidia-smi -L` lists more than one card, or `/dev/kfd` is there with more than
one `renderD` node in `/dev/dri` — AMD's cards as a container is given them — else the one server, as
before (§9). The launcher reads the machine's cards as the agent's runner does, and runs the one
server itself where the cards are not to be split. It stops what it started last time, never an
Ollama it did not start (it then starts nothing,
says so, and the script's one server finds the port taken), gives each try 30 s and stops what it
started when it gives up, and gives its servers the start-up's
environment less the hub's token, the shared store, `OLLAMA_NO_CLOUD=1`, and with `--pinned`
`OLLAMA_KEEP_ALIVE=-1` where the environment has not said. `gpm-agent ollama-stop` stops them.

**Known limits.** A change of layout where the agent runs Ollama — a model landing that does not
fit one card — stops the servers at once, as a vLLM restart does, cutting requests in flight; the
pinned models are loaded again on the next pass. On a machine the pool rents, a card's server that
dies is not started again by itself: the router answers for the machine with `503`, naming the
card, until the host is given up as any whose engine stops answering. A server per card that puts
part of a model on the processor is seen as on the processor only where none of it is on its card
(D81) — which the fit of D191 is there to prevent.

## 3. What it reports — facts

Read-only, cheap, no privileges: operating system and architecture; accelerators (kind, name,
memory each; for an NVIDIA card its compute capability and the driver's version, for an AMD card
what **AMD cards** below lists); total and
available system memory; free disk where the engine keeps models; engine name, version and whether
it answers; models on disk with sizes; models loaded. For whisper.cpp, `engine.compute` says where
the running server computes, as it said when it started: on a card (`{gpu: true, backend:
"CUDA0"}`, or `Metal`, `Vulkan0`) or on the processor (`{gpu: false, backend: "CPU"}`, with the
CUDA library's own line where it gave one), and nothing until it has said — a build made with CUDA
can find no card it runs on.

**What a probe reads** (D330): every program a probe runs — `nvidia-smi`, AMD's tools,
`sysctl` — is a literal command with no input, started leading a process group of its own and
given its time limit (five seconds); at most 1 MiB of what it prints is read, as it comes and
without blocking, and a program past that or past its time is killed with everything it started,
its output closed, and its answer is none, as for a program that fails (a list cut short is not
the list); its error stream is not read. A command whose stopped run is still alive — one stuck
in the kernel does not die of a kill — is not started again, by its same arguments, until that run
dies; nothing else is held back. A run so withheld is no answer and is never taken for "no card":
Ollama's runner keeps the cards and memory of its last look (§2.4), as it does wherever
`nvidia-smi` is installed and gives no answer, and the patient re-ask of an agent of `auto` as it
starts waits for the run to die, within its sixty seconds. A probe's program leads a process group
of its own, so a group kill of the agent's does not reach it: the agent kills it itself. A system
file a probe reads is none where it is longer than 1 MiB or not text.

**The cards are looked at off the facts call** (D330). One look at the cards —
`accelerators`, and whether each maker's driver is here while that look read none of its cards
(`cards_unread_by_kind`, below) — runs in a thread of its own: begun as the agent starts and by each
facts call that finds no look under way, never two at once. A facts call waits for the look at most
2 s, then answers with the last whole look; the look goes on and a later call takes it. So a card
tool that is slow or hangs never costs the pool its answer, nor holds up the agent's other verbs.
An answer's cards and its flags always come from one look, judged together, however old:
`cards_read_age_s` says how long ago, in seconds to a tenth, that look ended — about 0 for one that
ended while this call waited for it. The agent's first look is waited for to its end, so no answer
says it could not tell the cards for want of time; a first look that fails fails the call, and a
later one that fails, or could not run a tool (above), leaves the last whole look standing, said
once in the agent's log — a tool withheld for five minutes no longer: the look is then said as it
is, that make's cards unread, so a card that died with its tool stuck is not hidden from the pool. The rest of the facts — memory, disk, each engine's part — is read at the
call, the engines' while the cards are looked at. Ollama's runner looks at the cards for its layout
(§2.4) in a thread as well. As the agent stops, the tools a look runs are killed and no other is
started.

**AMD cards** (D302), on Linux: every PCI device the kernel's `amdgpu` driver holds — a device
under `/sys/bus/pci/devices` whose `vendor` is `0x1002` and whose `driver` link ends in `amdgpu` —
that the agent was given is one accelerator of kind `rocm`. Nothing else decides: not a name, a
device id, a PCI class or an amount of memory, so a data-center card, a desktop card and a
processor's own graphics are each listed, with what the kernel says of them. A card the older
`radeon` driver holds, or no driver, is not listed, nor a card's sound device. On Windows and macOS
no AMD card is read.

**Given**: the kernel's files say what the whole machine holds, to a container as well, while a
program reaches a card only through the kernel's device nodes — `/dev/kfd`, the one ROCm computes
through, shared by every card, and the card's own render node, `/dev/dri/renderD<n>` — and a
container holds the nodes it was given. So no AMD card is listed where `/dev/kfd` is not there,
and a card is listed only where one of its render nodes is: the entries of `/sys/class/drm` named
`renderD<n>` whose directory lies below the card's (the nearest directory above it whose
`subsystem` is `pci`). A card the kernel's files name no render node for is not held to one. A
partitioned card is one PCI device and is listed once — and a container given only the render
node of a partition after the first may list no card: those nodes are believed to lie below
platform devices, not the card's (unverified; D302's named limit). A
container given an NVIDIA card on a machine whose processor has AMD graphics so reports NVIDIA's
card alone, as `nvidia-smi` in a container lists only the cards given to it.

Each entry:

| Field | Read from | Present |
|---|---|---|
| `kind` | — | always: `rocm` |
| `name` | `amd-smi`'s `asic.market_name`; else `rocm-smi`'s `Card Series` for the card's device id and revision; else the kernel's `product_name` (some server cards carry one); else `AMD card 1002:<device id>` (`AMD card` where the id could not be read) | always |
| `memory_bytes` | the device's `mem_info_vram_total`, in bytes | always; `null` where it could not be read |
| `unified` | — | always: `false` |
| `pci_address` | the device's name on the PCI bus, `0000:c1:00.0` | always |
| `device_id` | the device's `device` file, as `0x74a1` | where read |
| `memory_used_bytes` | the device's `mem_info_vram_used`, in bytes | where read |
| `driver` | `/sys/module/amdgpu/version` | only where the driver's module states a version: a packaged driver does, the kernel's own does not |
| `target` | `amd-smi`'s `asic.target_graphics_version` — the LLVM target, `gfx942`, `gfx1100` | only where `amd-smi` is installed and says one |

`name`, `memory_bytes`, `unified` and `driver` mean what they mean for an NVIDIA card; an AMD card
has no compute capability, and its `target` is never put in that field. A processor's graphics is
listed with the memory the kernel calls its own (`unified: false`): what it may borrow of the
machine's memory is not counted.

The kernel's files are read at every look at the cards, with no program and no privilege, so a machine
with none of AMD's tools — a container given a card — says the same of a card's memory. The tools
are asked only where the kernel lists a card, and only for what it does not say: `amd-smi static
--asic --bus --json`, each of its rows matched to a card by the row's PCI address (`bus.bdf`), and
`rocm-smi --showproductname --csv` only for a name still missing, matched by the card's device id
and revision together (`Card Model` and `Device Rev`, against the device's `device` and `revision`
files: AMD sells cards of different names under one device id), found by its header — never by a
row's place; a release that prints no revision names no card. What they said is kept while the
machine's cards are the same: an answer that names every card and its target is not asked for
again — neither changes while the machine runs — and what was learned of a card is not lost to a
later asking that failed. Where a card was left without a name or a target they are asked again
after one minute, and after twice as long each time nothing more is learned, up to an hour, and
only the tool that may yet say what is missing — so no program is started at most looks, and a
tool that hangs, or a card with no target to give, is not asked about every minute for ever. A
look that asks a slow tool is answered for by the look before it (above) until it ends. Their
output is another program's: a key that is missing,
renamed or of another shape, a value of `N/A`, an address given twice with different answers, or
output that is not JSON or not text yields nothing for that field — never an error, never a guess
— and what the kernel said stands.

**The cards' order** is that of their PCI addresses — domain, bus, slot and function, as numbers —
the same at every start. It is not said to be the ROCm runtime's numbering, which
`ROCR_VISIBLE_DEVICES` takes: that is read apart, from the kernel's compute nodes, where a card is
to be pinned (§2.4), and
nothing may choose a card for an engine by its place in this list. `pci_address` says which card
an entry is.

**The machine's, and each engine's.** `agent` says the agent's `version`, the `protocol` of this
answer, every protocol it speaks (`protocols`: `["1","2"]` for an agent of one engine, `["2"]` for
one of several) and its identity (`id`, §2.1; `null` until minted). In protocol 1 the machine and
its one engine stand side by side, as they always have: `disk`, `engine`, `allows`,
`engine_environment`, `engine_settings` and `out_of_service` — whether it keeps its models unloaded
as out of service (D306), said at every look so the pool tells an agent that knows the word from an
older one — beside the machine's. In protocol 2 the machine's are
said once — the system, memory, accelerators and capabilities, `cards_unread`,
`cards_unread_by_kind` and `cards_read_age_s`, `machine_id`,
`min_free_disk_bytes`, `allows.delete` — and each engine's under its name in `engines`: its
`disk`, `engine`, `allows`, `engine_environment`, `engine_settings` and `out_of_service`, as protocol 1
says them.
An engine whose facts cannot be read says so in its own section — `engine` as `{name, answers:
false, detail}`, the reason also in `error`, `disk` null — and the others' stand as they are, so one
engine's fault never takes the agent's answer, or the other engines, with it. An agent of one engine
answers protocol 1 as it always has.

**`machine_id`**: a hash identifying the booted machine the agent runs on — the same for every
agent on one machine, so the pool can tell which of its hosts share one. It is sha256 of a fixed
label, the operating system's own machine id (macOS's platform UUID, Linux's `/etc/machine-id`,
Windows' `MachineGuid`) and the current boot's id (macOS's boot session, Linux's `boot_id`), cut to 16
hex characters: never the id itself, of no use off the pool, and — on macOS and Linux — new after a
reboot, so two virtual machines cloned from one image are told apart once booted (Windows gives no boot
id the agent reads, so there it is the machine's alone). Where no id can be read it is `null`, read
again with the next facts, and the pool treats the host as alone on its machine. Two containers on one kernel read
the same boot id but usually different machine ids, and so as different machines.

For Ollama (D207, D288): each model on disk with its size and digest as `/api/tags` gives them, and
`engine.models_loaded_sizes` — for each loaded model, what it holds at the context it was loaded
with. Ollama's `llama-server` runner leaves the weights out of its `/api/ps` figure for some builds
(under 0.40.21, 0.65 GB for a model of 5.2 GB on disk), so the agent counts it otherwise:

- **On a Mac, at its runner process's physical footprint**, read from the kernel
  (`proc_pid_rusage`, `RUSAGE_INFO_V2`'s `ri_phys_footprint`, through `ctypes`; no program is run).
  The runner is the process started with `--model` on the model's weights file — the store's
  `blobs/sha256-<hex>` named by the one model layer of the tag's manifest, compared by real path —
  among the children of the server this agent runs where its process is known, else among every
  process of this user. A model two runners hold is not read. The runner maps the weights from the
  file and macOS gives those pages back on demand, so the footprint (1.9 GB for that model) is what unloading
  the model gives back in the terms D251 counts available — not its files. Where no runner is found
  or the read fails, Ollama's figure is taken as said.
- **Elsewhere, at its size on disk where Ollama's figure is under half of it** (or absent): where a
  card has memory of its own the weights are copied into it, and a model holding its weights holds
  about its files. A figure of half the files or more is taken as said, since a runner may rightly
  hold less than a file it does not load whole (60% of its file said, and right, for one build).
  A raised figure still leaves out what the runner holds for its context beyond the weights.

Each row says which figure it gives: `size_bytes`, the figure counted; `size_from` — `footprint`,
`disk` where it was raised (or Ollama said nothing), `engine` where it is Ollama's own;
`reported_bytes`, Ollama's own figure whichever was counted, which is what the pool keeps (D207);
`vram_bytes`, Ollama's `size_vram` as said. With one server per card (§2.4) the row is one server's
copy, as the router in front of them answers it.

From facts the pool **derives the host's capabilities** (`apple-silicon`, `cuda`, …) instead of
trusting what someone typed, and the console can say *before* a change is applied that a model
set does not fit this host's memory or disk, by how much.

**An answer of "no accelerator" is not taken for a change** (D289). A machine does not lose its
cards between two looks, but an `nvidia-smi` that fails — a driver fault, often until a reboot —
makes the agent's facts say `capabilities: []`; taken at its word, the pool would resolve the host's
set without the cards, and its agent would delete the builds that need them. So the pool keeps each
platform an answering agent found since the supervisor started, beside whatever its answer names
now, and gives one up on a single answer (D302): from Linux, where the agent says
`cards_unread: false` — no driver left whose cards it read and cannot now — and that platform's
driver is one the agent tells from none and does not give as there: each kind its
`cards_unread_by_kind` gives as `false`, and `cuda` alone from an agent that says no kind (before
D302 an AMD card was found through `rocm-smi`, whose failure such an agent does not tell from no
card). The driver was removed. **Each platform found is judged on its own, whatever else the answer
names**: another platform named neither takes the place of one found before nor keeps it — an
answer that names `rocm` and gives `cuda` as `false` gives `cuda` up; one that names `rocm` and
does not say `cuda`'s driver is gone keeps both; "none" after both makes from an agent that says no
kind gives `cuda` up and keeps `rocm`. An answer that could not tell (`capabilities: null`) changes
nothing, and an agent that does not report unread cards, or one away from Linux, says nothing that gives
a platform up: what the pool found from it stays until the supervisor is started again. And
`cards_unread: true` in the facts says that an NVIDIA driver is there (`nvidia-smi` on the PATH, or
`/proc/driver/nvidia/version`) whose cards this look could not read — the test the agent makes at
its start (D161), made on every facts call — though this agent has read NVIDIA cards on this
machine before (`cards_read`, remembered in its state file): a fault, not a machine with no card. A
driver installed on a machine where no card was ever read is not flagged, and that machine is given
the builds without a card. Where its agent says so, names no platform, and no platform is known
otherwise (typed in configuration, or found before), the pool sends that host no set until the cards
are read (`set_held_for_cards`, once, naming whose cards), and the plan names no deletion for it.

The same holds for AMD's cards (D302), by a flag of their own. `cards_unread_by_kind` — on Linux
`{"cuda": …, "rocm": …}`, anywhere else `{}` — says it for each make, and `cards_unread` is true
where either is. Each is one of three: `true`, the driver there, no card of it read by this look,
and one read here before — the fault; `false`, its cards read by this look, or its driver not
there — the only answer the pool takes for a driver removed; and `null`, the driver there, no
card of it read by this look, and none ever read by this agent — a driver installed on a machine
with no card, or, just after an upgrade, cards the agent before it read and this one cannot. The
agent cannot tell those two apart, so it flags neither (the machine is given the builds without a
card where the pool knows no platform for it) and the pool, where it found that platform before,
keeps it — whether the answer names another platform beside it or none. AMD's driver is there where an AMD card or its driver is — a device of AMD's on the
PCI bus whose `class` is a display controller's or a processing accelerator's (`0x03…`, `0x12…`)
and which no other driver holds; or the kernel's `amdgpu` module loaded (`/sys/module/amdgpu`); or
`amd-smi` or `rocm-smi` on the PATH; and it is unread — `true` — where this look read no AMD card
though this agent has read one on this machine before (`amd_cards_read`, remembered apart from
NVIDIA's). The card on the bus
is what tells a driver being loaded again, or one that would not load after an update, from a card
taken out: the module is gone in both. A card another driver has — one passed through to a virtual
machine, one only the older `radeon` drives — is not counted. So "none" after an AMD card is the
driver removed only once no such card is on the bus, the module is not loaded and neither tool is
installed. **Where one
make's cards are unread while another's were read, the agent says `capabilities: null`** — it
could not tell — and still lists the cards it read: on a machine with an NVIDIA card and a
processor's AMD graphics, an `nvidia-smi` that fails would otherwise leave `["rocm"]`, named as
all the machine has: a supervisor started during the fault would send it the set of a machine of
AMD alone, and one from before D302 would take the NVIDIA card for gone. This pool holds the same
line whatever an agent names (above), since a platform it found leaves only by an answer that says
its driver is gone: an agent from before D302 that names the make it could still read loses
nothing — neither where it says `cards_unread: true` of NVIDIA's, nor where its `rocm-smi` fails
beside an NVIDIA card it reads — and nor does an agent that says `null` of one make and names the
other.

An AMD card may also be left unused on purpose while it stays on the machine — a processor's own
graphics whose driver its owner unloads, a card a container is no longer given. To the agent that
is a driver that would not load: it says the card unread for as long as it is so, and there is no
driver to repair and no card to take out. The way out is the operator's: the host's `capabilities`
typed in the pool's configuration always stand, and the hold's own words say so; or the card made
no longer this driver's — bound to another driver, or turned off in the machine's firmware — with
the module unloaded and AMD's tools removed, which the agent then says as the driver gone.

**The cards are the machine's, whatever engines the agent runs** (D302). `cards_unread`,
`cards_unread_by_kind` and the `capabilities: null` above are in the machine's part of the facts,
said once in either protocol and the same for every engine. What the agent has read before —
`cards_read`, `amd_cards_read` — has no file of the machine's to be kept in, so it is written in
every engine's state file (§2.1), at every look, where that look read a card of the make or any
engine's file says one was read, and is true where any engine's file says so: an engine added to
the agent later — even while the cards cannot be read — takes the note at the agent's next look,
and an engine taken out of it, the one that first read them included, does not make the machine
forget its cards (an agent whose engines are all changed at once starts with none read, as one
newly installed does). An older single state file
carried into its engine's takes both with it as written, and two files merged keep each where
either says it.

A capability typed in configuration that the facts contradict is an error shown in plan, not a
silent override in either direction.

## 4. What it may do — and what it may not

| May, when the pool asks | Why it is bounded |
|---|---|
| **Pull a tag** | Only a tag the supervisor names, which is only ever a variant in the pool's catalog for this host's capabilities. Never from a request. Refused if free disk would fall below a floor. One pull at a time on the machine, across every engine its agent runs — and, on an agent of several engines, none beside an engine's install or a file the pool sends; one that moves no further for five minutes (Ollama's check of a model's digest: 30 s more per gigabyte) is stopped as a failure |
| **Load, pin, or unload a model** | To make `residency` true, model by model (D272): a `pinned` model is loaded and pinned; an `on_demand` one is left to the engine |
| **Unload every model it holds for the pool, out of service** (D306) | Only when the pool's set says `out_of_service` — the same whole set, never a smaller one — and only the models the pool put there: its set, and any this agent pinned or fetched that has left it; never the machine owner's own, nor one Ollama holds for ever for its owner (said, with why, in `left_loaded`). Each engine through what it does when a model leaves what it holds: Ollama releases this agent's pins and unloads each (`keep_alive: 0`); an engine whose server the agent starts with what it holds is told to hold none, which stops it — whisper.cpp forgetting the build it served, vLLM where the agent runs it stopped and not started by its keeper while the pool holds none. One whose engine could not be stopped yet (a vLLM still starting) is said in `left_loaded` too, and its memory not given back yet (`given_back: false`) until a later set stops it. A load under way when the word arrives finishes first and is given back with the rest. Nothing is fetched, loaded or deleted meanwhile, and no deletion wait runs. Remembered in its state file and told to each engine — whisper.cpp's keeper then holds no build, vLLM's is held none — so neither its keeper nor an agent restarted starts an engine with a model before a set comes without the word, even where the give-back has not run yet; Ollama's servers per card keep their layout; then the waits earlier failures left start afresh, the engine is started at once, whatever stopped it, and each pinned model on disk is loaded at once — beside a download from before, which goes on, never behind it — by a look of its keeper begun then, once any begun while out has ended. A state file that cannot be written (a full disk) stops nothing: the change is taken, and said (`state_not_written`) until a write succeeds, tried again at every set; an agent restarted before then reads the file's older word, which the pool's next set corrects — it sends the word at every pass |
| **Report surplus models** | Models on disk that no pool configuration names are *listed*, with sizes and whether this agent fetched each (D289) |
| **Delete a model it fetched itself, once the pool's set no longer names it** (D289) | Only a tag in the agent's own record of what it fetched — a pull it finished — kept in its state file beside its settings, which survives its restarts; a pull whose model is on disk already when its turn comes is not made, nor recorded. Only once every set the pool sent this host has left it out for ten minutes (counted from the first such set since the agent started; a set that names it again ends the wait), and never before the pool has sent a set since the agent started; never one loaded (serving a request, held by the agent, or held for ever by the machine's owner — Ollama's `keep_alive: -1` — on any of its servers, and nothing while one of its servers per card does not say what it holds), starting (vLLM's `models_loading`; whisper.cpp's own delete stops or restarts its server without it first) or being pulled; through the engine's own delete (Ollama's `DELETE /api/delete`; the build's directory for the others, its complete marker first, so nothing reading the directory meanwhile takes it for a whole model), before the pass's fetches and again after its releases. Never a model on disk before the pool named it, one the machine's owner fetched by hand into a store it shares with the pool (Ollama's), or one fetched before gpm-agent 0.50.0, which kept no record: those are surplus. A tag found gone from the disk is forgotten. Ollama, vLLM and whisper.cpp keep the record. Refused altogether where `allow_delete: false` |
| **Delete any other model** | Only as an **explicit operator action in the console** — never by the supervisor's own reconciliation, so no configuration change, bug or pass can delete a model the agent did not fetch. The tag is typed again to confirm; a tag this pool requires on that host is refused; and the agent refuses all deletion when its own configuration says `allow_delete: false`, which the machine's owner sets and the pool cannot change |
| **Restart the engine, apply engine settings** (parallelism, keep-alive, models held at once) | Only through a command the **operator wrote into the agent's own configuration on that host** — or, for an engine the agent runs itself (§2.3), by restarting its own process with the pool's numbers. The pool can ask for it to be run; it cannot say what it is |
| **Install an engine, and switch its version** (§2.3) | Only where the machine's owner set `install_engines: true`. An engine name from the agent's own list and a version — never a URL, path or command; only from the engine's official repository, each file checked against its published digest and, where the platform has one, its pinned signature. Switched only when the pool asks, after draining the host; the previous version kept for going back |

| May not, ever | |
|---|---|
| Run a command the pool supplies | The agent has no "run this" operation. Its verbs are the closed list above |
| Read or send request or response content | It is not on the request path and has no access to it |
| Update itself | Upgrades are the operator's package manager, like the pool's own |

The closed verb list is the security property: compromise of the pool's admin key lets an
attacker make a host download *catalogued* models, restart its engine and — where the machine's
owner has not switched it off — delete models that can be pulled again: from the console, or by
taking out of a host's set a model its agent fetched (D289). It never lets them read
traffic or reach anything that is not a model, and no verb runs code the pool chose.

**Several engines change none of it** (D214). Each engine's verbs are the same closed list, scoped
by the engine's name — a name from the agent's own settings, never a path, a URL or a command — and
nothing the pool says can add an engine to an agent or move one engine's models into another's
directory. One agent answers to one key for every engine it runs: whoever holds it reaches each of
them within these bounds. An owner who wants an engine's key, restarts or upgrades apart from
another's runs an agent for each (§2.1).

## 5. Keys and enrolment

A third key role, **agent key** (`gpmg_…`), never interchangeable with the other two: the agent
refuses app and admin keys by name, and the control API and router refuse an agent key.

```sh
# on the host
uv tool install gpm-agent   # a lasting install; a start at login is refused from uvx's cache
gpm-agent init              # mints the key, prints it once, stores only its hash (0600 on
                            # macOS and Linux; on Windows, only under the user's profile, §2.3),
                            # and mints the agent's ID (§2.1)
gpm-agent serve             # loopback by default
```

The operator adds the host in the console with its agent address; the key goes where every
other host credential goes — an environment variable on the pool's machine, named in
configuration, shown in the console only as set ✓ / missing ✗. **Test connection** gains an
agent step: reach → authenticate → facts → what would be pulled, and how many gigabytes.

**On a host reached by SSH tunnel** the agent stays on loopback over there, exposed to nothing,
and configuration gives its port rather than a URL:

```yaml
transport: { type: tunnel, ssh_host: workstation.local, remote_port: 11434 }
agent:     { remote_port: 8095, bearer_env: WORKSTATION_AGENT_KEY }
```

The pool opens a **second supervised forward** for it, with the host's own SSH settings and
pinned host key. The two forwards are independent: adding, moving or removing an agent never
touches the one the engine's traffic is on.

## 6. In the console

**Hosts** gains, per host with an agent: derived capabilities, memory and disk, engine version,
agent version and last contact; and a progress line while a pull runs. **Models** shows fit
(set size against this host's memory and disk) and surplus — of each surplus model, whether its
agent downloaded it and when it is deleted (in about how many minutes, once no longer loaded, or
why it could not be), and a **Delete** button for an operator. Adding or changing a model set
shows in **plan** what each agent would download, in gigabytes, and (`agent_delete`, D289) what it
would delete — the models leaving its set that it fetched itself, with their sizes and the wait
its agent says — and what it keeps: one it did not fetch, or all of them where the machine's owner
forbids deleting, or its agent is older
than 0.50.0. Read from what each agent last said; neither is said for a host out of service, whose
agent fetches and deletes nothing — or, older than the word, is sent no set (D306) — nor one whose
agent runs another engine than the configuration names, or cannot read its cards where the edit types
no platform for it, which is sent no set.

A host whose agent stops answering keeps serving: the engine is verified by the probe as it is
today. The console says the agent is unreachable, and how to bring it back — the pool only dials an
agent and cannot start one: `gpm-agent serve` on the machine, `gpm-agent startup add` to start it with
the machine (D154, D306); nothing is inferred from its silence.

## 7. The protocol

Six verbs, all behind the agent key, in two versions of one protocol (D214 (4)). The list is
closed, and a test fails until it is edited on purpose to admit another.

| | Protocol 1 | Protocol 2 |
|---|---|---|
| The machine's: `GET /facts`, `POST /heartbeat` | `/agent/v1/…` | `/agent/v2/…` |
| An engine's: `PUT /models`, `DELETE /models`, `POST /engine`, `PUT /engine/version` | `/agent/v1/…`, for the agent's one engine | `/agent/v2/engines/{engine}/…` |

Protocol 2 is a scope and a version, not a verb: the same verbs, bodies and answers, each engine's
under its name. `{engine}` is one of the engines the agent's settings name — the closed list — and
anything else is `404 no_such_engine`, said only to the agent's key. **An agent of one engine
speaks both**: protocol 1 exactly as before, its facts saying `agent.protocol: "1"` — which a pool
that speaks only 1 requires — beside `agent.protocols: ["1","2"]`; and protocol 2 for that one
engine. **An agent of several engines speaks 2 alone**: every protocol 1 path is
`404 several_engines` but `GET /agent/v1/facts`, which still answers, with protocol 2's facts and
`agent.protocol: "2"` — so a pool that speaks only protocol 1 reads it and refuses the agent in its
own words (*the agent speaks protocol 2; this pool speaks 1*). A pool uses protocol 2 only where an
agent's `protocols` offer it; an agent from before says no `protocols`, and speaks 1.

The table below names each verb as protocol 1 does; in protocol 2 the engine's are under
`/agent/v2/engines/{engine}`.

| Verb | Body | Does |
|---|---|---|
| `GET /facts` | — | §3 |
| `PUT /models` | `{tags, residency, residency_of?, out_of_service?}` — `out_of_service`, `true` only while the host is out of service, else left out (D306): the agent unloads the set and keeps it on disk (§4), and says it back with `out_of_service`, while out `given_back` — whether a give-back has run since the word — and, where a model stays loaded, `left_loaded` — by tag, why; `state_not_written`, why, while its state file cannot be written (a full disk) — what it was sent is taken all the same; anything but a boolean is `400 bad_request`; `residency_of`, by tag, a model's residency where it differs from `residency`, the host's (D272); each tag one of `tags`, each value `pinned` or `on_demand`, else `400 bad_residency`; `tags` naming more than one build is `400 one_model_only` — this machine holds one model, for every engine — the **whole** desired state | Starts working toward it in the background, one pull at a time — deleting, in the same pass, each model it fetched itself that the state no longer names (§4, D289) — and answers at once with where each tag stands (on disk, loaded, pulling with bytes, last error, `fetched_by_agent`), free disk, the owner's floor, `deletes_what_it_fetched` (false where the owner set `allow_delete: false`), `deletes_after_s` (how long such a model is out of every set before it is deleted), and the surplus, each with `fetched_by_agent`, while it waits out that time `delete_in_s`, and, where its automatic deletion failed, `delete_error`. A tag that failed is left alone for a minute, not retried every pass |
| `DELETE /models` | `{tag}` | §4's deletion by an operator, inside its bounds |
| `POST /heartbeat` | — | Touches the dead-man timer's file on a host the pool created (D63). No body, and no other bound: it can only *postpone* a shutdown the pool could equally cause by going silent. A machine nobody rented carries no timer, and the verb says so |
| `PUT /engine/version` | `{version, switch}` and nothing else — `version` is `latest` or a version in the engine's own form; `switch` is a boolean (D151) | Works toward that version in the background — resolving, fetching or building, checking, staging — and answers **at once**, even to a switch, with `engine.install` (§2.3). `switch: true` starts the staged version, or the previous one when that is the version named — a rollback — in the background. Refused: `403 installs_not_allowed` unless the owner set `install_engines: true`; `409 busy` (a switch running), `not_staged`, `foreign_engine` (an engine it did not start holds the port), `older_than_running` (older than the version running, and not the one before it); `400` for anything else in the body |
| `POST /engine` | `{settings}` — `null`, or `{workers, models_held, context?, cards_per_copy?}` as bounded whole numbers; `cards_per_copy` is 1, 2, 4 or 8, and refused for an engine that cannot split a model (D114) | Writes the engine's start-up environment to the file the owner named, if it changed; runs the owner's restart command; waits for the engine to answer; reports the exit code, the tail of the output, and whether the engine came back — or, for an engine the agent runs itself (§2.3), stores the numbers beside its versions and restarts its own server with them |

A tag travels in a body, never a path, and must be a plain model tag — a name, optionally
namespaced and versioned. Anything with a scheme, a space, `..` or a leading dash is refused
before the engine sees it. `manage_models: false` on a host keeps its agent to `GET /facts`.

**Engine settings are numbers, the command is the owner's (D41).** The pool says how many requests
at once and how many models held; the agent's engine adapter turns those into the engine's own
variable names, so no name or text from the pool is ever written to a file or put in a process's
environment. Where they are written (`engine_env_file`) and what restarts the engine
(`restart_command`, an argument list, never a shell line) live in the agent's settings on that
machine; without them the verb is refused and the console says what the owner would add. A restart
drops whatever the engine is doing, so it is an operator's act — the host id typed again, answered
at once and carried out in the background (D162) — with one exception: the supervisor's pass asks
for one to start an engine its owner installed that serves none of the set it holds yet, once every
model is on disk, never while the host serves its set or has requests in flight (D160), and sends
the numbers only where the owner set `engine_env_file`. The agent reports the settings back as the
same numbers, so the console can show *what the pool needs* beside *what is set* without knowing
any engine's vocabulary.

A pull is stopped by closing its connection, which is how the engine cancels one; nothing is
left installed. The agent only ever releases a pin **it** set: a model the machine's owner keeps
loaded for their own reasons is not the pool's to unload.

## 8. Build order

1. Agent with facts only; supervisor reads them; console shows them; capabilities derived.
2. Pull and load/pin/unload to satisfy the model set and `residency`; plan shows the download.
3. Operator-defined restart and engine settings.
4. The agent behind an SSH tunnel.
5. The agent on hosts the pool rents (§9). **Built** — packed, pushed, started, asked for facts,
   the preparation path (delivering D57), its own heartbeat verb, and the worker count changed
   while the host runs (delivering D56).

Still not built, and still waiting on a package index: installing the agent over SSH onto a
*configured* host that someone else owns.

One agent for several engines (D214) is built in S20's stages: the agent's side — its settings
naming its engines, each engine's own and the machine's shared, protocol 2 beside 1 — in stage 3;
the pool's side — its agents named once, several hosts on one agent, the pool's
ID — in stage 4; adding an engine from the console and `gpm-agent merge` in stage 6. Until stage 4
the pool speaks protocol 1 alone, so it drives an agent of one engine and refuses one of several.

Stages 1 to 4 are built. Every stage is tested against a real agent app and the fake engine: no GPU, no cloud account.

## 9. On hosts the pool rents (D63)

The offer does not state the facts that matter: machines with identical offers have differed
fourfold in throughput, for reasons visible only from the machine. So a rented host runs the same
agent, with the same closed verbs, and **the pool still dials**.

- **Put there by the pool, as a zipapp (D72).** Once the host's SSH answers, the pool copies a
  single `.pyz` — the agent and its pure-Python dependencies — and a key made for that host
  alone, and starts it with the host's own `python3` on the host's loopback. A host with no
  interpreter gets no agent, and joins without one. Nothing secret goes into the
  start-up script, which a provider stores and can read. The pool reaches the agent through a
  second forward on the SSH connection it already holds (stage 4).
- **The one secret it may carry: the hub's read-only token** (D184), only where one of the host's
  builds is a hub file the agent fetches — copied on that SSH connection's input as an owner-only
  file (`/var/run/gpm/hub.env`) and read into the agent's environment as `HF_TOKEN` when it
  starts; never on a command line, in its settings or the start-up script. Its engine's server is
  never given it.
- **Packed once a run, never once a state directory.** The archive is built from the agent
  installed beside the supervisor, and an archive an *earlier* run left on disk is not reused:
  a pool running today's agent would otherwise ship a file packed weeks ago. Seen live — every
  rented host was given an agent whose `init` predated the options the pool had begun sending
  it, and each one joined agentless with `unrecognized arguments`, silently, because the file
  was present and presence was taken for currency. Packing costs about a second per run.
- **It is the preparation path.** `PUT /models` works toward the model set and loads each model
  **as its own download finishes, while the next one downloads** (D57, completed by D83 — one
  load at a time, so two large models never contend for accelerator memory) rather than pulling everything and then loading
  everything — which left the accelerator idle through the whole last phase of a billing host,
  measured live at 78 seconds. `POST /engine` changes the worker count (D56). Neither needed a
  new verb.
- **One new verb, and more facts.** `POST /heartbeat`, with no body, touches the dead-man timer's
  heartbeat file — it runs **beside** the pool's SSH heartbeat, not instead of it, until it has
  been seen working on a live host — it can only postpone a shutdown the pool could equally cause by going silent.
  `GET /facts` adds load average, accelerator utilisation and memory, and measured generation
  rate. The verb list stays closed; the test that guards it is edited for exactly this.
- **Ollama on several cards** (D190). The start-up script starts the one server at boot, before the
  agent's archive is there. Once the agent answers, before any model is pulled, the pool asks it
  once to start its engine again (`POST /engine` with the host's own numbers — its workers, its set,
  its context); the pool's restart script then finds the archive and runs `ollama-start` (§2.4). The
  pool asks only where every model the host is for has a known size and the set fits the smallest
  card by its own sizing (D191) — otherwise the one server stays (`engine_one_server`). A host whose
  facts already say what the launcher chose (`engine.layout`) is not asked; a restart that does not
  come back is said (`engine_per_card_failed`) and the host prepares on what serves. A router found
  not running (`engine.layout.running` false, the engine not answering) has the engine started again
  the same way, three times at most, two minutes apart (`engine_per_card_recovered`). The install
  stops an agent already running by a pattern anchored to the agent's own command line
  (`… gpm-agent.pyz -c <settings> serve`), never the router or the launcher from the same archive.
- **The restart command is the pool's here.** On a host the pool created, what restarts the
  engine comes from the pool's own start-up material — what the pool creates is the pool's to
  configure — fixed at installation and never sent over the protocol. On a delegated host it
  remains the owner's (D41), unchanged.

Three rules keep the agent from becoming a new way to lose money:

1. **The dead-man timer stays an independent script**, armed first, with the instance-scoped
   credential. If the agent dies, the timer still fires.
2. **No agent is never fatal.** A host whose agent has not answered within `agent_wait_s` is
   prepared over the engine's API as before, the reason is recorded, and it joins.
3. **Installing it overlaps the first model download**, so it adds nothing to the billed path.

