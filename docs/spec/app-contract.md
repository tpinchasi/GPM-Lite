# Specification — The App Contract

> What an application can rely on when it talks to a pool. Versioned: this is **contract v1**.
> Reasons for each rule are in [../decisions.md](../decisions.md) (D1, D3, D15, D16, D22).

## 1. The boundary

The pool serves GPU compute; an app requests it. They share **one URL, one API key, and the
contract on this page** — nothing else.

| The app knows | The app never knows |
|---|---|
| The pool's base URL and its app API key | How many hosts exist, what kind they are, where they run |
| The engine's HTTP API | Providers, bids, leases, tunnels, recovery, cost |
| The model name it wants | Which host holds it, worker counts, memory |
| Standard HTTP outcomes: success, `401`, `404`, `503` + `Retry-After`, a transport error | Why capacity came or went |

Rules that keep the boundary real:

- **No pool server code is imported by an app.** An app depends on at most the client SDK (§4).
- **The pool never calls into an app.** Excess requests queue in the pool; nothing is pushed
  back into the app's configuration.
- **Apps never trigger recovery or spending.** They wait. Leases are opened by an operator or a
  run script, through the control API, with a different key (§3).
- **The pool's location is free.** Same machine, another machine, behind TLS — a configuration
  change for the app, never a code change.

## 2. The contract: the engine's API plus a small pool dialect

Requests and responses are the **inference engine's own HTTP API, passed through untouched**.
On top of it the pool adds a short, named dialect. Nothing else is added silently.

**Both shipped engines serve the OpenAI-shaped `/v1` paths** — `/v1/chat/completions`,
`/v1/completions`, `/v1/embeddings` — and the SDK's convenience methods use them by default
(D89). That is not translation: both engines genuinely speak these paths, so the same call
reaches a pool of either unchanged. Ollama also serves its own native `/api/*` paths, and apps
written against them keep working; a request is passed through on whichever surface it arrived.

**Anthropic's Messages format is served too** (D169): `/v1/messages` and `/v1/messages/count_tokens`,
for apps written with Anthropic's SDK — `Anthropic(base_url=<pool>, api_key=<pool key>)`. Every
model the pool serves is reached in either format: a request goes untouched to a host that speaks
its format, and is translated — answer, stream and errors back in the app's format — only where
the model is served by hosts that speak the other. What a translation cannot carry (thinking, PDF
documents, citations, server tools to an OpenAI-format host; `logprobs`, `n`, `response_format`
to an Anthropic-format one) is refused `400 unsupported_feature`, naming it, unless the request
sends `X-GPM-Unsupported: drop`. On Anthropic's paths the pool's own refusals take that format's
error shape — `{"type": "error", "error": {"type", "message"}}` — with `reason`, `detail` and
`retry_after_s` beside it.

Two differences between the surfaces matter to an app:

| | `/v1/*` | Ollama's `/api/*` |
|---|---|---|
| Streaming | **Off** unless `"stream": true` | **On** unless `"stream": false` |
| Structured output | `response_format` | `format` |

| Dialect item | Required? | Meaning |
|---|---|---|
| `Authorization: Bearer <app key>` | **Required**, loopback included | Admits the app to this pool (§3). `x-api-key: <app key>` is read the same, for clients of Anthropic's format; neither ever reaches a host |
| Logical model names | Opt-in per model, by the operator | A name listed in the pool's catalog resolves to the build suited to the serving host. The same request can therefore return a different build through the pool than against a bare engine — by design, only for catalogued names. Unlisted names pass through literally |
| Model actually served | Always reported | The response body's own model field (left untouched), and `X-GPM-Served-Model`, with `X-GPM-Host` and `X-GPM-Runtime-Class` |
| `X-GPM-Cost-USD` | On a whole (not streamed) answer from a hosted API | What the answer cost, in dollars, charged to the pool's hosted budget (D165) — the app is told what it spent |
| `X-GPM-Cost-Max-USD` | On a streamed answer from a hosted API | The most it can cost: headers are sent before the usage that prices it arrives. The exact cost is charged to the budget and written to the request log when the stream ends |
| `X-GPM-Unsupported: drop` | Optional | Where the request must be translated (D169): what the other format cannot carry is dropped rather than refused |
| `X-GPM-Translated`, `X-GPM-Dropped` | On a translated answer | Which formats it was translated between, and what was dropped at the app's asking — as the request named it, any character but printable ASCII written `?` |
| `X-GPM-Wait-S` | Always reported | Seconds this request spent waiting for a worker, so queue wait is never mistaken for generation time |
| Machine-readable `503` | Always | Body carries `reason` and `retry_after_s`; header carries `Retry-After`. A client that ignores the body still behaves correctly |
| `X-GPM-Session` | Optional | A name of the app's choosing for one conversation or job, up to 200 characters. Groups calls in the pool's request log, and its next request for the same model is offered the machine that answered its last, where that machine is among those it would be given anyway (D244): the engine there still holds what it read of the conversation. Never a wait. One app's sessions are never another's |
| `X-GPM-Affinity` (response) | On an answer from a machine to a request that named a session — never from a hosted API, nor where the operator turned affinity off or the name is longer than 200 characters | `kept` — the session's machine answered; `moved` — another did; `new` — the session had none. It says which machine answered, not what that machine still holds |
| `X-GPM-Runtime-Class` (request) | Optional | Pins the request to hosts whose served build is of the given class — for runs that must not mix builds |
| `X-GPM-Delivery`, `X-GPM-Attempts` (response) | Always reported | How the response reached the app — `stream`, `buffered`, or `stream-after-overflow` — and how many hosts were tried (§5.1) |
| `X-GPM-Delivery: stream` (request) | Optional, if the operator allows | Asks for tokens as they come from a host that can be interrupted, accepting that the stream may break (§5.1) |
| `X-GPM-Route` (response) | Always reported on an answer from a host | Where the answer came from (workloads.md §14): a workload's own machine `steady/rented`, or `when_full/rented` where it was rented for a burst; a shared machine it borrowed while it prepares `until_ready/shared`; a hosted API `until_ready/hosted` while the workload has no ready host of its own for the model, else `when_full/hosted`. A request on the app key alone is `steady/shared` on the shared workload's machines and `when_full/hosted` on the pool's hosted burst |

### Beyond chat: what a request asks for, and what it may carry (D142–D144, D149)

The path a request arrives on says what it asks a model to do — its **kind**. Each engine serves
the kinds it can, and a pool may run several engines (D93):

| Kind | Paths | Served by |
|---|---|---|
| chat | `/v1/chat/completions`, `/v1/completions`, `/v1/responses`; Ollama's `/api/chat`, `/api/generate` | Ollama, vLLM; hosted APIs (`openai-api`, `anthropic-api` and `gemini-api` by translation, S12, D231) |
| embeddings | `/v1/embeddings`; Ollama's `/api/embed`, `/api/embeddings` | Ollama, vLLM; hosted APIs (`openai-api`, `gemini-api` by translation) |
| transcription | `/v1/audio/transcriptions`, `/v1/audio/translations` — a `multipart/form-data` upload | vLLM; whisper.cpp transcribes only (its server answers no translation path) |
| ranking | `/v1/rerank` | vLLM |

Only these exact paths are forwarded. A model name resolves to a build that serves the kind
asked for; a name with no such build is refused `400 kind_not_served`.

**Pictures and sound travel inside the request.** A chat message may carry an image (an
`image_url` part whose URL is a `data:` URL, an `input_image` part, or Ollama's `images`) or
sound (an `input_audio` part), and the pool sends it only to a build that accepts that input. So
may what an embedding request embeds (`messages`, or `input` and its items) and a ranking's query
and each of its documents (a string, or an object of `content` parts), read the same way.
A picture or sound given by link, or a part type the pool does not know, is refused `400
media_not_inline`: a link would make the engine host fetch it from its own network.

**An upload is read as the pool reads JSON**: the `model` field once, in lower case, as a field
of its own and never as a file. The pool rewrites the form before forwarding it, so the engine
reads exactly what the pool checked; the file's bytes are not changed. A form it cannot read
cleanly is `400 bad_upload`.

**Every request body has a size limit**, `pool.max_request_mb` (default 24, under the 25 MB
the engines accept for an upload): over it is `413 request_too_large`, before the body is read.

**Pictures and recordings reach the same hosts text does.** On a pool that rents from a
marketplace, the operator of a rented host can read them (threat model T7).

### What else the pool could serve (D101)

`GET /pool/directory?q=` — with the app key, on the pool's one URL — returns the directory the
operator's pool keeps: every model in Ollama's library with its tags, and each one's builds on
the model hub where they have been looked up, each with the engine options its family has. Each
tag carries **`in_pool`**: whether a request may name it today. It is read-only and informational
— an app cannot add a model, and nothing it reads changes the pool; the operator adds models.
It is served from a cached copy, never by asking a third party while the app waits. The SDK's
`PoolClient.directory(query)` returns it. An optional addition: the contract version is unchanged.

### Status codes an app will see

| Code | Reason field | Meaning | SDK default |
|---|---|---|---|
| engine's own | — | Passed through | returned |
| `401` | — | Missing or wrong app key | raise `PoolAuthError`, never retried |
| `400` | `model_missing` | The body names no model, or is not one JSON object in UTF-8 | raise `PoolRequestError` |
| `400` | `ambiguous_field` | The body names `model`, `stream`, `response_format` or `format` — or a field that carries pictures and sound: `messages`, `input`, `query`, `documents`, a message's `content` or `images` — more than once, or in another letter case: an engine could read a different value than the pool checked (D141, D143). | raise `PoolRequestError` |
| `400` | `kind_not_served` | No build of this model that the pool could hold does what the path asks — a transcription asked of a chat model, or ranking on a pool with no engine for it | raise `PoolRequestError` |
| `400` | `input_not_accepted` | Every build of this model the pool could hold refuses what the request carries (a picture, sound) — or every host that could hold a build taking it is ready and either does not hold one or its engine reports the build there does not take it, and no host the pool could rent would | raise `PoolRequestError` |
| `400` | `media_not_inline` | A picture or sound was given by link, or as a part type the pool does not accept | raise `PoolRequestError` |
| `400` | `bad_upload` | An upload the pool could not read as one clean form, one naming the model twice, or a request with more than one `Content-Type` header | raise `PoolRequestError` |
| `400` | `content_encoding` | The request has a `Content-Encoding` other than identity; the pool reads only uncompressed bodies (D144) | raise `PoolRequestError` |
| `400` | `unsupported_feature` | The request must be translated to the other API format (D169) and carries what that format cannot — named in `detail`; on Anthropic's paths in that format's error shape | raise `PoolRequestError`; send `X-GPM-Unsupported: drop` to have it dropped instead |
| `400` | `option_not_honoured` | The request carries `X-GPM-Keep-On` or `X-GPM-Priority`, which would narrow where it may go and which this pool does not honour: refused rather than served where the app asked it not to be. Nothing is sent anywhere | raise `PoolRequestError`; send it without, or ask the operator |
| `413` | `request_too_large` | The body is over `pool.max_request_mb`; refused before it is read | raise `PoolRequestError` |
| `404` | `unknown_path` | The path is not an inference path of any engine this pool runs (§2: only those exact paths are forwarded). A path some engine serves, but none this pool runs, is `400 kind_not_served` instead | raise `PoolRequestError` |
| `404` | `model_not_in_pool` | The model is not in this pool's declared set; it will not be loaded on demand | raise `PoolRequestError` |
| `503` | `queue_timeout` | All workers busy for longer than the queue limit. Where a hosted API had answered busy, the body's `provider` says what it last said — `{host, status, message}` — and `detail` repeats it (D229); so does `no_eligible_host` where a provider's refusal left no host | wait and retry |
| `503` | `preparing` | A host is up but still loading the pool's models | wait and retry |
| `503` | `recovering` | The supervisor is bringing a host back | wait and retry |
| `503` | `hosts_unreachable` | Configured hosts are not answering | wait and retry |
| `503` | `no_offer` | Renting is authorised but no acceptable offer exists right now | wait and retry |
| `503` | `no_lease` | Waiting cannot help until an operator acts: no host this request may be served from holds the model, and nothing will come to — only a machine the pool rents could and no lease of the pool's that may rent is open (or it is past its hours), or the pool rents no machine that would hold it, or none at all. Anything that may still come is waited for instead: a machine of the operator's that holds it, in whatever state unless taken out of service (`hosts_unreachable`); a hosted API the request may reach (§3); a lease that may rent, however new, before its first machine exists (`machine_starting`). Sent with an app key only — a workload's key has its workload's own lease behind it `Retry-After` is 60 s | **fail fast** with `PoolUnavailable` (overridable) |
| `503` | `machine_starting` | Only a machine the pool rents could serve this model — no machine of the operator's in service holds it, nor a hosted API the request may reach — every machine the pool could rent for it would serve this request, none that holds it is ready, and a lease of the pool's that may rent is open: the pool is starting one for it as the lease's caps allow, or one is on its way, which `detail` names (D315). The refusal is the asking: a machine is rented for a model while its requests keep arriving, so an app that stops asking may find the machine given up unused. Sent with an app key only, never to a request kept off rented machines. `Retry-After` is 30 s; a machine takes minutes to be ready | wait and retry |
| `503` | `no_eligible_host` | Hosts are ready, but none may take this request. `detail` says which: the request arrived on one engine's own path (`/api/chat`, say) and every ready host runs an engine that does not serve it — the detail names both and the paths that reach every engine — or none holds a build of this model that satisfies the request's schema requirement or pinned runtime class, or takes what it carries — while a host that would is not ready, or after one that would failed this request; or the model is not ready yet on the ready machines that hold it — still downloading or loading there, or failed — while they serve their other models, the detail naming them (D277). Where only hosted APIs out of money could serve it, `provider` names one and `detail` says since when, in its own words (D230). A model only a machine the pool rents could serve, with no such machine ready while a lease that may rent is open, is `machine_starting` instead | for a path no ready host serves, call the `/v1` paths; otherwise wait and retry |
| `503` | `host_lost` | The host serving this was taken away before any of the response reached you; nothing partial was sent (§5.1) | wait and retry |
| `503` | `uploads_full` | The pool is holding as many request bytes as it allows (`pool.max_held_request_mb`) | wait and retry |
| `503` | `hosted_budget_spent` | Only a hosted API could take the request now, and the pool's hosted budget, which every hosted answer is paid from, has no room left for its worst case (D166); a machine freeing serves it | wait and retry |
| `504` | `generation_timeout` | The whole request was sent, and the engine did not answer in time: an answer that comes back whole, within its wait on the host that took it (§5 rule 7) — the detail names the build, the host, the wait and where it came from; a stream, within the longest an engine may stay silent before its first byte (`pool.upstream_read_timeout_s`). Not a host failure: it is not re-run on another host | **fail fast** — sending it again would take as long again |
| `504` | `run_limit_exceeded` | The model ran past the longest one run of it may take — its workload's `max_run_s` for that model (workloads.md §1) — counted from when the pool sent the request to an engine. The pool stopped it and did not run it again. A stream already begun is not answered so: it is cut (§5 rule 6). An addition (D314): the contract version is unchanged | **fail fast** — sending it again would take as long again |

```json
{"error": "no_capacity", "reason": "recovering", "retry_after_s": 30,
 "detail": "rented host outbid; re-bidding on the same machine"}
```

**A browser is answered only from the console's address** (D241). The router sends
`Access-Control-Allow-Origin` — and answers a browser's preflight — only for an `Origin` listed in
the operator's `console.try_models.console_origins`, which is how the console's *Try a model*
screen sends a request as an app. A web app in a browser at any other address cannot read the
router's answers: call the pool from the app's server, where its key also belongs. A client that
sends no `Origin` — every SDK — is answered exactly as before. An engine's own `Access-Control-*`
response headers are never relayed, to anyone: the router alone says which browsers may read.

## 3. Keys

- **App key** — permits inference and `GET /pool/status`. Nothing else.
  `GET /pool/status` lists each shared host by `host_id` with its `state` and `last_error` — while
  a host's agent fails to prepare a model, its own reason with how often it has tried and when it
  tries next, cleared when the host is ready — and `supervisor: {running, heartbeat_age_s}`:
  routing carries on without a supervisor, but nothing is probed, recovered, rented or released
  until it is back (D163).
  **Hosted APIs** (D164–D167): an answer may come from a hosted model API the operator configured,
  after the pool's machines, within the pool's hosted budget (workloads.md §13). The request and
  the answer pass through untouched as ever; what the app sends then reaches that provider. `GET
  /pool/status` with an app key shows the pool's hosted budget and what is left of it.
- **Named app key** (`gpma_`, D193) — an app key the operator made for one app by name, on the
  control API, the CLI (`gpm app create <name>`) or the console. It is an app key in every way an
  app can see: the same requests, the same answers, the same `GET /pool/status`; it never reaches
  the control API. Its requests are counted under its app's name in the pool's stats. The app does
  nothing different — it is given one URL and one key, as ever.
- **Workload key** (`gpmw_`) — permits inference on one workload's hosts and `GET /pool/status`
  for that workload's view; nothing else ([workloads.md](workloads.md) §3, D115). Minted when the
  workload is created, expires with its lease. `/w/<name>/v1/…` means the same as `/v1/…` and is
  refused `403 wrong_workload` with another workload's key. A workload that has ended answers
  `503 workload_ended`, with no `Retry-After`: there is nothing to wait for. A workload may serve
  several models (D118): the request names one of them, as always; any other is `404`, naming the
  workload's models, and `GET /pool/status` lists them in `model_set` and, while some are still
  coming up, in `borrowing_models`.
- **Provisioning key** (`gpmp_`) — lets one application create, read and end its own workloads
  under `/pool/provisioning/…` on this listener, within a grant its operator set (D117). It never
  requests a completion and never reaches the control API. The SDK's `WorkloadProvisioner` uses it;
  the workload's own key is made in the program and only its hash is sent.
- **Admin key** — required for the control API and the console. **Never interchangeable with
  the app key**: an app able to request a completion must not thereby be able to open a lease,
  change a ceiling or release a host.
- Sent as a bearer header, never a cookie. Stored hashed. Created, rotated and revoked from the
  CLI; two app keys may be valid at once so rotation needs no downtime.
- The key is required **on loopback too**. Any web page open in a browser on the same machine
  can send requests to `127.0.0.1`; a required header closes that.
- Off loopback the listener additionally requires TLS — a bearer key over plain HTTP is a
  published key. Its certificate may be a private CA's: the SDK trusts one it is given (§4).

**What each model does, and which the operator chose** (D345, D350, D351, D362; an
addition — the contract version is unchanged). `GET /pool/status`, with an app key or a workload's,
says of the key's own models — the pool's set, or the workload's — and never which host holds one:

```json
"models": {
  "ranker-en":     {"kinds": ["rerank"], "inputs": [], "languages": ["en"], "ready": true,
                    "best_for": {"rerank": ["default"]}},
  "listener-he":   {"kinds": ["transcribe"], "inputs": ["audio"], "languages": ["he"], "ready": false,
                    "best_for": {"transcribe": ["he"]}}
},
"best": {
  "rerank":     {"default": {"inputs": [], "input_languages": ["en"], "ready": true, "choice": 2, "choices": 2},
                 "by_language": {}},
  "transcribe": {"default": null,
                 "by_language": {"he": {"inputs": ["audio"], "input_languages": ["he"], "ready": false,
                                        "choice": 1, "choices": 1}}}
}
```

- `kinds`: what the model's builds that this pool could hold serve (`serves`); `inputs`: what they
  take besides text (a build that transcribes takes `audio`); `languages`: the languages their input
  is in, only where every build says (`languages` in the catalog); `ready`: whether a ready machine
  or hosted API the key may use holds it now — a request for one not ready is waited for, or rents,
  as ever.
- `best_for`: what the operator chose the model for **now** — per operation, `default` (every
  language without its own) and the ISO 639-1 codes it is chosen for (`pool.best`, or the
  workload's, hosts-routing-capacity.md §3.2). Only on a model the key may use. Where the operator wrote an ordered list, only
  the list's answer now carries it: its first ready model, or its first where none is ready.
- `best`: the same choice, said by operation and language **without a model's name**, each entry
  with what its model takes and whether it is ready: what an app that knows only what it wants done
  reads — "write the prompt in English" where `input_languages` says so — and its place in the
  operator's list (`choice` of `choices`: 2 of 2 is the second choice, the first not being ready).
  An operation the operator chose
  nothing for is absent. The answer follows readiness: an app reads it again when it asks.
- **Advice only**: the pool never substitutes on its own. A request still names its model, as
  always; an app sending one reads the name from `models`.

Requests are otherwise anonymous. The pool does not distinguish between apps holding the same
key: an app counted apart holds a named key of its own (D193); separation — its own hosts, lease
and budget — is by workload ([workloads.md](workloads.md), D115), or by separate pools.

## 4. Client SDK

A small Python package (`httpx` only). **Waiting for capacity is its default behaviour** — an
app opts *out*, not in.

Its core is an **HTTP transport**, not a wrapper function, so the retry behaviour sits
underneath whatever client library the app already uses, with no call-site changes:

```python
from gpm_client import PoolClient, image_part, pool_transport, async_pool_transport

# An app using a higher-level client library: inject the transport once
client = SomeEngineClient(base_url=POOL_URL,
                          http_client_kwargs={"transport": pool_transport()})

# A script: call the pool directly
pool = PoolClient()                         # GPM_URL, GPM_API_KEY from the environment
reply = pool.chat("my-model:7b", messages, format=schema, session_id=sid)
reply.content, reply.served_model
vectors = pool.embed("my-embedder", texts)
pool.chat("my-vision-model", [{"role": "user", "content": [
    {"type": "text", "text": "what is this?"}, image_part("photo.jpg")]}])   # inline picture
text = pool.transcribe("my-speech-model", "call.m4a", language="he").text
ranked = pool.rerank("my-reranker", query, documents, top_n=5)            # best first
pool.wait_until_ready()                     # optional pre-flight for a batch driver
pool.status()["model_set"]                  # GET /pool/status, as the pool says it
pool.status()["models"]["my-model:7b"].get("best_for")   # what the operator chose it for (§3)
```

`wait_until_ready` returns once any host is ready. A ready host need not serve every model yet
(D277): a request for one still being fetched there is answered `503 no_eligible_host`, which the
SDK waits out like any other.

### Default retry policy

Every field is overridable per call, per client, or by environment variable, in that order.

| Situation | Default |
|---|---|
| `503` other than `no_lease` and `workload_ended` | Retry. Wait `Retry-After` if present, else exponential back-off 2 s → 60 s with jitter |
| Transport error before any response byte, other than a read timeout | Retry, same back-off |
| Read timeout: the request was sent and no answer came within the read time — for a whole answer, the longer of the client's own and the model's published wait (§5 rule 7) | **Not retried** — `PoolRequestError`, status 504, reason `read_timeout`. The pool may still be working on it; sending it again would run it twice (D144) |
| Failure **mid-stream**, after output was delivered | **Not retried** — `PoolStreamInterrupted`. The app has consumed partial output; only it can decide to redo the call |
| `401` | Not retried — `PoolAuthError` |
| Other `4xx` | Not retried — `PoolRequestError` |
| `503 no_lease` | Fail fast — `PoolUnavailable`; `wait_without_lease=True` to wait anyway |
| Total time allowed waiting — `max_wait` | **Configurable**; ships at 30 minutes. `GPM_MAX_WAIT_S`, `RetryPolicy(max_wait=…)`, or per call. `None` waits indefinitely (what batch drivers usually want) |
| Visibility while waiting | One log line per minute with the reason; optional `on_wait(reason, waited_s, next_try_s)` |

Retrying is safe because a chat or generate call has no server-side effect to duplicate: the
full conversation travels with each request, and tools are executed by the app, not the engine.

### What else it carries

- **Typed errors**: `PoolUnavailable`, `PoolStreamInterrupted`, `PoolRequestError`, `PoolAuthError`.
  `PoolRequestError.body` is
  the pool's error answer as it came, where it was a JSON object — what it says beyond its reason
  and words.
- **The facts of each call**: `served_model`, and — where the calling library exposes response
  headers — serving host, runtime class and `pool_wait_s`, so time spent waiting for capacity is
  never mistaken for generation time — and, for a hosted API's whole answer, `cost_usd`. Where headers are not reachable through the app's client
  library, the same facts are in the pool's request log, keyed by session id, for an offline
  join. (A context-local capture hook is a post-v1 item.)
- Sync and async variants of everything.
- **A pool whose certificate a private CA signed**: `PoolClient(verify="/path/to/ca.pem")` (and
  `AsyncPoolClient`, `WorkloadProvisioner`) checks it against that CA file in place of the
  system's authorities; unsaid, `GPM_CA_FILE` names it. An `ssl.SSLContext` may be given instead.
  **Checking cannot be turned off** — `verify=False` is refused: a key sent to a server not checked
  is handed to whoever answers. `verify` is for the client's own connection; given beside a
  `transport`, it is refused (that transport checks for itself). A certificate the client does not
  trust is `PoolUnavailable`, reason `certificate_untrusted`, at once — no wait makes it trusted.

**What it never contains:** host lists, provider names, bids, tunnels, or lease management.

## 5. Time budget — who waits, who retries, who cancels

Several layers can wait on one request. Unrelated, they produce abandoned work: a client gives
up while its request is still queued and retries, the request now exists twice, and a worker
eventually runs a generation nobody is listening to. Under load this feeds itself, and on
rented hosts the waste is paid for. The pool cannot know an arbitrary client's timeout, so the
contract states the budget.

1. **Cancel on disconnect.** When the client goes away the router cancels the upstream request
   and frees the worker at once, queued or generating.
2. **One layer retries for capacity — the client side.** The router's own cross-host retry is
   for one case only: the chosen host failed before the first byte **reached the client**. For a
   streamed response that is the first upstream byte; for a buffered one (§5.1) it is any point
   in the generation. It is attempted `max_redispatch` times (default **once**), on the next
   eligible host in priority order, and never for "no capacity".
3. **The SDK owns client timeouts**, split three ways; callers do not set raw ones.

   | Timeout | Covers | Default |
   |---|---|---|
   | connect | reaching the router | 5 s |
   | time to first byte | queueing + prompt processing | 300 s |
   | between bytes | a stalled stream | 60 s |

   **Invariant, enforced at configuration load:** `router queue timeout < SDK time to first
   byte`. The router always answers a queued request — with a worker or a `503` — before an SDK
   client would give up on it.
4. **Clients without the SDK get an early, clean answer.** The router's queue timeout defaults
   to 30 s, below common HTTP client defaults, then `503 queue_timeout` with `Retry-After`. The
   limits in force are published in `GET /pool/status`.
5. **The wait is bounded by the queue, the run by the pool.** A request takes no deadline of its
   own: it waits for a worker up to the queue timeout (rule 4), and an app that no longer wants the
   answer goes away (rule 1). The router does not judge whether a request could answer in time.
   Once a request is sent to an engine it runs until its answer is whole, its caller goes (rule 1),
   the pool's wait for it runs out (`504 generation_timeout`, rule 7), or its model's run limit
   passes (rule 6).
6. **How long a model may run is its workload's word** (D314). A workload may give each of its models
   a run limit, `max_run_s` (workloads.md §1); the shared workload's — an app key's — are the pool's
   (`pool.max_run_s`). The operator may set one for a model on one host, in the host's entry for it
   (hosts-routing-capacity.md §3, D321), which wins on that host. Unset, there is none. A request naming one of the model's builds by its tag
   is held to the model's limit. A run is counted from when the pool sends the request to
   an engine until its answer has all come back to the pool; a request run again after its host was
   lost is counted from its own send. Past the limit, the pool ends its request to the engine — the
   engine sees its connection close and stops, as when a caller goes (rule 1) — and:

   - where nothing of the answer has reached the app — a whole answer, or one held (§5.1) — it
     answers `504 run_limit_exceeded`, and does not run it again;
   - a stream already begun is **cut**: the app's connection is closed before the stream's own end,
     with no final frame and no end to its chunked encoding, as when a host is lost mid-stream. An
     HTTP client reads that as an error; the pool's SDK raises `PoolStreamInterrupted` once some of
     the stream has reached it. Nothing in the stream says why: the request log does (`failed`,
     `run_limit_exceeded`).
7. **How long the pool waits for an answer that comes back whole is per model and per host** (D321).
   A whole answer — any request not asked as a stream: a chat answer, a transcription — sends
   nothing until it is done, so the pool waits for it on the host it chose as long as:

   1. the model's run limit on that host, where its entry sets one (rule 6);
   2. else the model's own run limit, where its workload (or `pool.max_run_s`) sets one;
   3. else 3× the slowest of its recent whole answers on that host — the last 30 days, at most its
      newest 200 — never under `pool.upstream_read_timeout_s`;
   4. else, never run there, 3× its slowest recent whole answer on any host, never under the same;
   5. else, never run anywhere, `pool.first_run_wait_s` (an hour by default).

   Past it the answer is `504 generation_timeout`, not run again, its detail naming the build, the
   host, the wait and where it came from. A stream is never given a total from these: it may stay
   silent at most `pool.upstream_read_timeout_s` (300 s by default) — before its first byte and between
   its pieces — and runs as long as it keeps sending, up to its model's run limit where one is set.
   `GET /pool/status` publishes each model's wait as `limits.whole_answer_wait_s` (`{model: seconds}`)
   — the longest over the hosts that serve it, since an app cannot know which will answer — and a
   client without the SDK should listen at least that long plus `queue_timeout_s` for a whole answer.
   An engine on the pool's own machines is told the same end, a little later (D324), so one that has a
   deadline of its own and reads it no longer ends
   a run sooner: past the time the answer is the pool's, `generation_timeout` or `run_limit_exceeded`,
   saying which wait and whose. A hosted API is told nothing.

For non-streaming requests "first byte" is the whole response, so the time-to-first-byte budget
must cover the full generation: the SDK (D321) reads `limits.whole_answer_wait_s`
from `GET /pool/status` before a call when it has not in 10 minutes — one look, never waited out or
retried, a failed look leaving the call as it was — and from any status it reads, and gives a call
to a model the longer of its own read time and that model's wait plus `queue_timeout_s` plus 30 s, so
the pool's own `504` arrives first. A model the pool names no wait for takes the longest it names. A
pool that publishes none leaves the SDK's timeouts as they were.

### 5.1 Buffered delivery from hosts that can be interrupted (D62)

An interruptible host can vanish with no notice, and a streamed response is by then partly in
the app's hands. So, **by host kind**, the router may hold a response until it is whole:

| Host kind | Default | |
|---|---|---|
| `rented-interruptible` | `buffered` | The operator may set `stream` |
| `rented-on-demand`, `fixed-remote`, `local` | `stream` | These do not vanish without notice |

`GET /pool/status` publishes the policy under `delivery`, so an SDK can size its
time-to-first-byte from it; the pool's own SDK widens its budget to the published figure and
never shortens it.

A buffered response is delivered as **the same frames, verbatim and in order**, in the engine's
own streaming format: an app that asked for a stream still parses a stream, and the body is
byte-identical to a direct one. Only the timing differs — **time to first byte becomes the whole
generation**, so rule 3's note on non-streaming requests applies, and `GET /pool/status`
publishes the delivery policy for the SDK to size its budget from. The "between bytes" timeout
does not run while the pool is buffering.

If the host is lost while buffering, the app has received nothing, so the pool runs the request
again itself (rule 2). Generation has no side effects — a tool call is returned to the app, never
executed by the pool. If no host can take it, the app gets a retryable `503`.

- A response that outgrows `max_buffer_mb` (default 16) is flushed and streamed from there on,
  marked `stream-after-overflow`, rather than failed.
- Cancel-on-disconnect is unchanged: the app's connection stays open while the pool buffers.
- A model's run limit (§5 rule 6) counts while the pool buffers: past it, a held answer is
  `504 run_limit_exceeded` and is not run again.
- An engine plug-in may declare a keep-alive frame that is harmless in its stream format, sent
  while buffering so that an intermediary's idle timeout does not cut the connection. Where an
  engine declares none, nothing is sent.

## 6. Versioning

The contract on this page has a version, reported in `GET /pool/status` and in an
`X-GPM-Contract` response header. Adding an optional dialect item is a minor change; changing
or removing one, or changing a status-code meaning, is a major change. The SDK follows semantic
versioning and states which contract versions it speaks.
