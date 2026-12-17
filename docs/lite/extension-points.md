# The map for add-ons: where features outside the core plug in

GPM-Lite is a core. Some features — speech output, picture and video generation, serving plans,
answer caches, several models per host and others — are not in it, and are meant to come back as
add-ons. A feature that plugs in through an existing interface (the `gpm.engines` and
`gpm.providers` entry points, the agent's engine table, the request-kind tables) needs nothing
from this file. This file lists, for each feature outside the core, the places where it had to be
wired in **by hand** — the spots an add-on mechanism has to reach. It is a map for anyone building
one; no general add-on mechanism exists yet.

Each entry: the file and function, and what the feature hooked there. Decision numbers (D123) and
story numbers (S12) refer to the design history of the project GPM-Lite was cut from.

## Verda provider

Nothing by hand: it was a `gpm.providers` entry point (`server/pyproject.toml`) and an export of
`gpm_server.providers`.

## Plan assistant (console plan chat, D204)

- `server/src/gpm_server/router/app.py`, `create_app` → `lifespan`: started a background task
  (`_assistant_watch`) next to the registry refresher; the watcher and its helpers
  (`_call_self`, `_ask_assistant`) sent requests through the router's own ASGI app in process.
- `server/src/gpm_server/router/app.py`, `_who`: recognised the router's in-memory
  `RouterState.internal_key` (`state.py`) as the reserved app `console` before named app keys.
- `server/src/gpm_server/router/app.py`, voices' key check: refused the pool's own chat key.
- `server/src/gpm_server/supervisor/control.py`, `create_control_app`: the routes
  `POST/GET/DELETE /pool/workloads/plan-assistant[/{id}]`, and a `plan_assistant` field in
  `GET /pool/status`.
- `server/src/gpm_server/config.py`: `ConsoleConfig.plan_assistant` and the validator
  `PoolConfig._plan_assistant_runs_here`, called from the model validator's list.
- `server/src/gpm_server/db.py`, `SCHEMA`: the `assistant_requests` table.
- `server/src/gpm_server/console/static/app.js`: the `api.askPlanChat/readPlanChat/
  cancelPlanChat` calls and `planChatPanel(status)` drawn inside the serving-plan builder.
- `server/src/gpm_server/app_keys.py`: the reserved app name `console` (kept).

## MCP server package (`gpm-mcp`)

Nothing by hand in the pool: a separate workspace package (root `pyproject.toml` members, CI's
package loop and ruff paths). It used only the public app contract.

## PyTorch engine, ONNX engine, container builds and trained-model uploads

Removed together: they shared `engines/trained.py` (`TrainedModelEngine` and its three
subclasses), the trained-build fields of `Variant`, the `predict` request kind and the upload
path. Their `gpm.engines` entry points (`onnx`, `container`, `pytorch` in `server/pyproject.toml`)
and the agent's engine table entries went with them. Wired by hand:

- `server/src/gpm_server/config.py`, `Variant`: the fields `spec`, `max_batch`, `needs`, `port`,
  `start`, `accelerators`, `weights`, `example`, `task`, `dtype`, `variant`, `quantized`,
  `memory_in_turns_gb`, `decode_in_tiles`, `fps`, `steps`, `unguided` and their validators
  (`_a_pytorch_build` and others); `kinds()`/`accepts()` read a pytorch build's task and an ONNX
  build's `spec`. `PoolConfig`: the `containers:` (D180) and `models:` (D182, `ModelsConfig`)
  sections, `trained_build_specs`, `rented_container_build`/`rented_container_tags`/
  `container_build_of`, `builds_accelerators`, and container branches in `rented_image`,
  `engine_port`, `engine_setup`, profile images and `_why_not_rented`. `serves` lost `predict`.
  Left as stubs then: validators that refused `serves: [sound]`/`[enhance]` (removed with sound
  and enhancement, below).
- `server/src/gpm_server/supervisor/service.py`: the hold verb's per-build `specs`
  (`trained_build_specs` + `directory.with_memory_figures`) in `_ask_agent`'s hold answer;
  `_serves_as_built`/`_serving_checks` (an engine's `serves` probe); upload delivery
  (`_deliver_uploads`, `deliver_uploads_to`, `_send_upload`); registry logins; the container image
  check (D331) and its warnings; container residency. The hold verb's `specs` field went
  with it.
- `server/src/gpm_server/supervisor/agents.py`: `send_file` (the agent's `PUT /model-file`).
- `server/src/gpm_server/supervisor/renting.py`: the container start line, port and image in
  `image_for`; `weights_through_agent`, `rented_weights_dir`, `in_place` agent install;
  `registry_login_for` and the login passed to `provider.create`; the failed-images store
  (`image_failed`, `failed_image_refusal`, ...) and its refusal steps in the bidding pipeline;
  image/download sizes in sizing; the one-card sizing branch (`pytorch_needs_for`,
  `_one_card_floors` in `policy_for`); specs and upload delivery in the rented hold.
  `supervisor/workloads.py` plan check: `failed_image_refusal`.
- `server/src/gpm_server/supervisor/hostagent.py`: the agent's `--in-place` flag.
- `server/src/gpm_server/supervisor/control.py`: `/pool/models/uploads`, the relay,
  `/pool/models/trained` (`trained_api.register`), registry-login and failed-image routes,
  `PATCH /pool/containers`, the containers confirm in `PUT /pool/config`, trained branches in
  `_add_sources`/`_builds_to_add`, the hub's write token in `/pool/models/hub-credential`
  (the read-only token stays), pytorch voices in `_built_in_voices`, `weights` in the engine
  status's `pool_variants`, `containers_enabled`/`failed_images` in `/pool/status`.
- `server/src/gpm_server/configplan.py`: `containers_turned_on`, memory figures, `_never_loads`.
- `server/src/gpm_server/providers/base.py` (+ `fake.py`, `vast.py`, `runpod.py`): the
  `private_images` capability and the `registry_login=` argument of `create`.
- `server/src/gpm_server/translate.py` and `router/app.py`: picture → predict translation,
  speech/sound/enhance to a build's predict, and the translation `isinstance` branches
  (`default_steps`) in the router.
- `server/src/gpm_server/router/videos.py` (since removed with video): the local clip run limit
  from `pytorch_builds`.
- `server/src/gpm_server/engines/base.py`: the `PREDICT` kind in the kind tables.
- `server/src/gpm_server/db.py`: the `failed_images` table.
- `server/src/gpm_server/sizing.py` / `directory.py`: `pytorch_needs_for`, `clip_memory_gb`,
  `memory_estimate_bytes`, `build_memory_bytes`, `with_memory_figures`.
- `client/src/gpm_client/client.py`: `predict()` (sync and async) and `Prediction`.
- `server/src/gpm_server/console/static/app.js`: the "Add a trained model" panel, registry
  logins, uploads, the container line on hosts, failed images, the predict try-kind, the hub's
  write token row.
- Agent: `app.py` `_installed_server` (onnx/pytorch `InstalledServer`) and the `model-file`
  verb (D182, now seven verbs); `engines.py` `engine_facts`; `installs.py` `RELEASES` and
  `_source_for`/`_carried_sets`; `prerequisites.py` `ForPytorch` and the `pytorch` parameters;
  `settings.py` `KNOWN_ENGINES`/`INSTALLABLE_ENGINES`/`AGENT_STARTED_ENGINES`, `run_containers`,
  `docker_socket`, `container_in_place`; `cli.py` default dirs/URLs and `--in-place`;
  `ports.py` bands; `sources.py` mirrors; `modelhub.py` `safetensors_header` and fetch by
  `include` pattern (D208); `rocm_sets.py` (PyTorch's and ONNX Runtime's ROCm sets).

## Video (jobs, hosted clips, chat about a clip)

Removed together: video as a job (`POST/GET/DELETE /v1/videos[/{id}[/content]]`, S25, D256–D259),
the router's job runner (`router/videos.py`, `video_jobs.py`), the clip store and sealing
(`clip_store.py`, `sealing.py` — used by nothing else; voices keep their own), clips made by a
hosted API (`router/hosted_videos.py`, `hosted_video.py`, `translate_gemini_video.py`, D340),
speech-driven clips (D337), clips given sound (D354, D355), the best model per clip input (D362),
and a chat reading a clip as video (`video_url` parts, D334). Wired by hand:

- `server/src/gpm_server/router/app.py`: `create_app` built `videos.VideoRunner(state)`, started
  its `run_forever()` task in `lifespan` beside the registry refresher, and set
  `app.state.videos`; the routes `GET /v1/videos`, `GET /v1/videos/{id}`,
  `GET /v1/videos/{id}/content`, `DELETE /v1/videos/{id}` and `_video_caller_refused`; in
  `inference`, a branch before the workload check sent `video_jobs.PATH` to `videos.create`.
  `_what_models_do` drew `best` per clip input (`by_input`) and `best_for` per input. The
  `RUN_LIMIT_HEADER` constant lived in `router/videos.py`; it is now `run_limits.RUN_LIMIT_HEADER`.
- `server/src/gpm_server/supervisor/control.py`: `GET /pool/videos`, `DELETE /pool/videos/{id}`
  and the `videos` block of `GET /pool/status` (defaults the console's try form used).
- `server/src/gpm_server/supervisor/service.py`, `_asked_unserved`: counted queued `video_jobs`
  rows per model as the second figure (jobs) of what asks the shared lease for a machine (D315).
  The strategy's count of queued jobs went with it: it
  counts requests per model (`strategies.decide_rent_for_model(model, requests, ...)`).
- `server/src/gpm_server/config.py`: `PoolSettings.videos` (`VideoJobsConfig`, with
  `SpeechDrivenConfig` and `FoleyConfig`) and the speech-track size check in its validator;
  `Price.video_per_second`, `video_rate` and the `video` branch of `prices`; `Variant`'s
  `video` in `serves` and `inputs` and two validators; `VIDEO_INPUTS`, `BEST_BY_INPUT_KIND` and
  the per-input layer of `read_best`/`best_as_written` (the `BestModels` shape keeps its input
  level, holding `ANY_INPUT` alone); `PoolConfig.takes_video_input`, `every_rented_machine_does`,
  `_clips_from_hosted_apis_or_machines`, `video_to_audio`, `video_fps`.
- `server/src/gpm_server/state.py`: `RouterState.hosted_clips`; a `SPEECH_TRACK` branch in the
  rent-would-serve check.
- `server/src/gpm_server/engines/base.py`: the `VIDEO` kind; the inputs `video`,
  `reference_images`, `speech_track`, `source_video`. The tables `SAID_ONLY_INPUTS`,
  `ENGINE_SAID_INPUTS` and `CATALOG_SAID_INPUTS` are kept, empty, with their rules in
  `catalog.takes`/`select_variant` and `state.py`.
- `server/src/gpm_server/engines/openai_api.py`, `inputs_of_content`: the `video_url` part (now
  refused as an unknown part, `media_not_inline`).
- `server/src/gpm_server/engines/gemini.py`: `VIDEO` in `kinds` and the `video_*` members the
  job runner called (the hosted-clip engine interface, D340).
- `server/src/gpm_server/router/budgets.py`: `HostedBudgets.hold_again` and the `capped` hold.
- `server/src/gpm_server/db.py`: the `video_jobs` and `speech_clip_days` tables and the
  `video_jobs` column migrations.
- `server/src/gpm_server/console/static/app.js` (+ `index.html`): the Videos screen and nav link,
  `api.videos/removeVideo`, the try form's "Make a video" kind (`videoInputs`, `followJob`,
  `tryPause`, the job branch of `send.onclick`), video in `tryMediaNode`/`tryShow`, the
  *reference pictures* word in the Models screen.
- `client/src/gpm_client/`: `video.py` (questions about a clip, the `[video]` extra with PyAV),
  `video_jobs.py`, `PoolClient`/`AsyncPoolClient` `ask_about_video`, `create_video`,
  `video_status`, `list_videos`, `wait_for_video`, `video_content`, `delete_video`, and the
  `VideoFailed`/`VideoWaitTimedOut` errors. The transport's `WITHIN` and `UNSENT_ONLY` request
  extensions (D325) are kept; no method sets them now.
- Root `pyproject.toml`: the `av` and `numpy` dev dependencies.

## Realtime (live voice sessions, S21, D227)

Nothing in the kind tables beyond the `REALTIME` entry; the session relay (`router/realtime.py`)
was its own module. Wired by hand:

- `server/src/gpm_server/router/app.py`, `create_app`: the WebSocket routes `/v1/realtime` and
  `/w/{name}/v1/realtime` and their shared `_realtime` (key, workload, certificate and plan
  checks before `realtime.relay`).
- `server/src/gpm_server/media.py`: `most_per_answer` and `answer_cost` (a session's hold and
  charge).
- `server/src/gpm_server/config.py`, `Price`: `audio_output`, `cached_audio_input` and the
  `realtime` branch of `prices`; `Variant.serves`' Literal. `audio_input` is kept (sound heard in
  a chat, D232).
- `server/src/gpm_server/hosted_prices.py`: the `realtime` list mode in `SERVES_BY_MODE` and
  `_media_price`. `supervisor/hosted_api.py`: `realtime` in `KINDS`.
- `server/src/gpm_server/console/static/app.js`: the realtime price fields, the "live voice"
  kind tick and picker group.
- `client/src/gpm_client/client.py`: `realtime()` (sync and async).
- `server/pyproject.toml`: the `websockets` dependency (used by nothing else).
- `tests/fakes/fake_hosted_api.py`: the `/v1/realtime` WebSocket route.

## Sound generation and speech enhancement (S29, D346–D349, D358–D360)

Served by no carried engine since the PyTorch engine went; what was left:

- `server/src/gpm_server/engines/base.py`: the `SOUND` and `ENHANCE` kinds, and
  `RequestFacts.seconds` (a sound's length, a recording's to clean).
- `server/src/gpm_server/engines/openai_api.py`: `SOUND_PATH(S)`/`ENHANCE_PATH(S)` in
  `_KIND_BY_PATH`, `sound_facts` (with `SOUND_FIELDS` and its bounds) and `enhance_facts` (the
  form reader, through `audio_header`) in `facts`; their `is_streaming` branches.
- `server/src/gpm_server/router/app.py`: both paths in `_MEDIA_PATHS`; in `inference`, the
  `sounds.max_seconds` check and the `enhancements` switch (`enhancements_off`) before any host
  is chosen; a buffered-only delivery, the picture-size hold limit and the `answer_too_large`
  refusal for both kinds; `_downstream_headers` copied a translation's own `headers` (a sound's
  length, rate, channels, seed).
- `server/src/gpm_server/router/answers.py`: `NEVER_KEPT` held `ENHANCE` (the table is kept,
  empty); `KEPT_HEADERS` kept `x-gpm-seconds`, `x-gpm-sample-rate`, `x-gpm-channels`,
  `x-gpm-seed`.
- `server/src/gpm_server/config.py`: `PoolSettings.sounds` (`SoundsConfig`) and
  `.enhancements` (`EnhancementsConfig`); `sound`/`enhance` in `Variant.serves` and the stub
  validator that refused them; `Variant.accepts` gave an `enhance` build audio.
- `server/src/gpm_server/console/static/app.js`: the try form's "Make a sound" and "Clean a
  recording" kinds.
- `client/src/gpm_client/`: `sound()`, `enhance()`, `transcribe_cleaned()` (sync and async),
  `Sound`, `Enhanced`.

## Speech output and voices (S21 speech, S24 voices, D253–D255, D269, D280, D319)

Hosted speech (`openai-api`'s `/v1/audio/speech`), registered voices, voices sent inline and
`read_as` went together; on-machine speech had already gone with the PyTorch engine. Wired by hand:

- `server/src/gpm_server/engines/base.py`: the `SPEECH` kind; `RequestFacts.speed` and
  `.read_as`. `engines/openai_api.py`: `SPEECH_PATH(S)` in `_KIND_BY_PATH`, `SPEECH_FIELDS`,
  `speech_facts` in `facts` and its `is_streaming` branch. `engines/hosted.py`: `SPEECH` in
  `kinds` and its paths in `inference_paths`.
- `server/src/gpm_server/translate.py`: the speech section (`SPEECH_PATH`, `OPENAI_VOICES`,
  `REGISTERED_VOICE`, `CARRIED_VOICE_FIELDS`, `speech_voice`, `read_as_answer`,
  `read_as_written`); a translation's `speaks_in(sample, transcript)` and `media_type`.
- `server/src/gpm_server/router/app.py`: the routes `GET /v1/audio/voices`,
  `DELETE /v1/audio/voices/{id}` (and `/w/{name}/…`), `POST /v1/audio/voices` taken in `_bounded`
  before `_inference`; in `_inference`, the voice opening (registered or carried, `voices_off`,
  `no_such_voice`, `invalid_voice`), the `read_as` answer by the pool, the
  `speaks_registered_voices` engine filter (`voice_local_only`), the per-day count of inline
  samples (`counted_on` in `record`, given back when no host took it), the answer cache skipping
  voiced and `read_as` requests, `translation.speaks_in`, a translation's `media_type` in
  `_downstream_headers`, and the speech branch of `_worst_case`/`_charge`.
- `server/src/gpm_server/media.py`: `speech_cost`, `longest_speech_s`.
- `server/src/gpm_server/config.py`: `PoolSettings.voices` (`VoicesConfig`); `Price`'s
  `per_million_characters` and `per_second` and the `speech` branch of `prices`; `speech` in
  `Variant.serves`.
- `server/src/gpm_server/state.py`: `RouterState.voices()`. `supervisor/service.py`: the voices'
  sweep task (`_keep_voices`, `forget_unreached_voices`, `voices()`). `supervisor/control.py`:
  `GET /pool/voices`, `DELETE /pool/voices/{id}`, a revoked key's voices removed
  (`voices_removed` in the revoke answers), `voices` in `GET /pool/status` and each build's
  `voices` (`_built_in_voices`). `app_keys.py`: `hashes_of`.
- `server/src/gpm_server/db.py`: the `voices` and `inline_voice_days` tables.
- `server/src/gpm_server/hosted_prices.py`: the `audio_speech` list mode.
  `supervisor/hosted_api.py`: `speech` in `KINDS`. `router/answers.py`: `SPEECH` in
  `SAME_EVERY_TIME`.
- Whole modules gone: `voices.py` (the sealed store and the sample reader) and `audio_header.py`
  (WAV/FLAC/MP3 header reader, used only by voices and enhancement).
- `server/src/gpm_server/console/static/app.js` (+ `index.html`): the Voices screen and nav link,
  `api.voices/removeVoice`, the try form's "Speak text" kind (`speechInputs`, voice choice,
  "Find this key's voices"), speech price fields, kind tick and picker group.
- `client/src/gpm_client/`: `speech()`, `read_as()` (sync and async), `Speech`, `ReadAs`;
  `localcache` kept speech as same-every-time and skipped `read_as`.

## Picture generation (S21 pictures, D224–D226, D231 pictures, D242, D246, D326)

Making and editing pictures (`/v1/images/generations`, `/v1/images/edits`) on hosted APIs
(`openai-api`, `gemini-api` by translation, OpenRouter's `/images`) and the repeatable-picture seed.
**Kept:** a picture *read* inside a chat request — `image_url`/`input_image` parts, Ollama's
`images`, `inputs: [image]` on a build, the `image` input in `INPUTS`, `RequestFacts.pictures_in`
and its per-picture floor in a hosted hold (now `router/app.py`'s `_TOKENS_PER_PICTURE_SENT`),
Gemini's `inlineData` for a chat picture, the Anthropic block translation and
`examples/ask_about_a_picture.py`. Wired by hand:

- `server/src/gpm_server/engines/base.py`: the `IMAGE` kind, `GUIDANCE` and `UNGUIDED` (a build
  distilled to draw without guidance, D326), and `RequestFacts.pictures`, `.characters`,
  `.partials`. `engines/__init__.py` re-exported them.
- `server/src/gpm_server/engines/openai_api.py`: `IMAGE_PATH(S)` in `_KIND_BY_PATH`,
  `IMAGE_FIELDS`, `MOST_PICTURES`, `image_facts` and `edit_upload_facts` in `facts`, the edit
  branch of `rewrite_model` and the picture branch of `is_streaming`. Nothing carried raises
  `InvalidField` now; the router still turns one into `400 invalid_field`.
- `server/src/gpm_server/engines/hosted.py`: `IMAGE` in `kinds` and its paths;
  `engines/gemini.py`: `IMAGE`, `pictures_think`, `picture_usage`; `translate_gemini.py`: the
  pictures section (`image_request`, `image_response`, `picture_usage`, size→ratio table) and the
  two paths in `Translation`/`unsupported`.
- `server/src/gpm_server/catalog.py`: `takes()`' `unguided` argument and the guidance rule; the
  build traits went from `(kinds, inputs, unguided)` to `(kinds, inputs)` (`config.build_traits`,
  `state.py`'s holders, `_said_unguided`). The agent's `unguided` word beside a build's inputs
  (`agent/models.py`) and its reading in `supervisor/agents.py` and `control.py`; the console's
  "draws without guidance".
- `server/src/gpm_server/router/app.py`: `_OPENAI_MEDIA_READER`/`_MEDIA_PATHS` (the reader for
  picture paths no engine claimed); the `IMAGE` branches of `_worst_case` and `_charge`; the
  picture-size buffer limit (`delivery.max_picture_mb`); picture links fetched into the answer
  (`X-GPM-Picture-Links`); `answers.wanted`'s `seeded` argument. `router/answers.py`: `seeded()`
  and `IMAGE` in `might`/`wanted`. `state.py`: `link_client`.
- Whole modules gone: `media.py` (picture/speech/realtime holds and costs; the chat-picture floor
  moved to `router/app.py`) and `picture_links.py` (fetching a provider's picture links, with its
  public-address checks).
- `server/src/gpm_server/config.py`: `Price.per_image`, `per_image_in`, `image_input`,
  `image_output` and the `image` branch of `prices`; `image` in `Variant.serves`;
  `DeliveryConfig.max_picture_mb`. `hosted_prices.py`: the `image_generation`/`image_edit` list
  modes. `supervisor/hosted_api.py`: `image` in `KINDS`. `hosted_presets.py`: OpenRouter's
  `paths` entry (the `paths` mechanism stays, empty). `engines/multipart.py`: `parse`'s
  `repeatable` (an edit form's `image[]`). `supervisor/control.py`: `https:` in the console's
  `img-src` (a picture answered as a link).
- `server/src/gpm_server/console/static/app.js`: picture price fields (`MEDIA_PRICE_FIELDS`),
  the "pictures" kind tick and picker group, picture words in the price lines, the try form's
  "Make a picture" kind (with pictures to draw from, sent on the edit path). The try form's
  generic renderer of media in an answer (`tryMediaIn`, `tryMediaNode`) stays.
- `client/src/gpm_client/`: `images()`, `edit_image()` (sync and async), `Pictures`,
  `picture_seed` and the helpers behind them; `localcache`'s `SEEDED` kinds and picture paths.
- Best model per operation (D350–D353): nothing hand-wired — `BUILD_KINDS` follows
  `Variant.serves`, so `image` left the tables with it.

## Serving plans and substitutes (S19, D198–D204)

A workload's `serve` (steady, `until_ready`, `when_full`, rules, reserved workers, a substitute
model, defaults for the request options), the plan check's readback, the JSON Schema, the console's
plan builder and the steady switch. A workload's spending policy is its `bursts` again (D165), and
a `serve` sent is refused in words. **Kept:** the request options (`priority`, `keep_on`, D201) —
moved whole from `serving_plan.py` to `request_options.py` (`OPTIONS`, `request_options`,
`kept_off`, `why_kept_off`), now with no plan defaults — and `X-GPM-Route` with the labels a
workload's own fields always had (`steady/rented`, `until_ready/shared|hosted`,
`when_full/hosted|rented`). Wired by hand:

- Whole module gone: `serving_plan.py` (`parse_serve`, `compile_policy`, `from_bursts`, `route`,
  rules, `narrowing`, `steady_wanted`, readback, timeline, `json_schema`, `EXAMPLES`), and
  `serving-plan.schema.json` in both packages.
- `server/src/gpm_server/router/app.py`: `_plan_routing`, `_reserved_for`, `_steady_kinds`; the
  per-source budgets in `_budgets_of`; `_route_for` labelled by the plan (now fixed labels from the
  host and the workload's fields); on the request path, the plan's option defaults, the
  `X-GPM-Substitute` header, the rules that kept a hosted-alone model off hosted APIs, the `Need`
  fields set from the plan's routing, the `again` callback that re-judged the plan while a request
  waited, the per-source hosted hold (`reserve_now`, `Budget` per source under a hosted total),
  `substitutes_now`, the rules' words in `no_allowed_source`, the `substitute/<model>` route and
  `X-GPM-Substituted-For`; `"substitute": ["never"]` in the options `GET /pool/status` lists.
- `server/src/gpm_server/router/dispatch.py`: `Need.borrow_kinds`, `borrow_while_ready`, `order`,
  `again`, `hosted_ids`, `hosted_order`, `hosted_moments`, `reserved`, `no_burst`, `steady_kinds`,
  `reserve_now`, `substitutes`; `Assignment.substituted_for`/`substituted_model`; `Dispatcher.rank`
  (a plan's order before the tiers), `reserved_in_use`, `_reservation_waits`, `_substitute_needs`
  and the substitute loop in `acquire`. `models.Worker.workload` and `.reserved`.
- `server/src/gpm_server/router/budgets.py`: budgets kept per id (`Hold.budget_id`, `.route`;
  `hold`'s `budget_id`, `total`, `route`; `left`'s `budget_id`) — one budget per workload now.
  `db.py`: the request log's `budget` column and `RequestRecord.budget`.
- `server/src/gpm_server/router/registry.py`, `refresh`: read the gaps, the supervisor's heartbeat,
  the rules in force and the steady switches each look. `state.py`: `plan_for`, `shorthand_for`.
- `server/src/gpm_server/supervisor/workloads.py`: `parse_policy`'s `serve` branch (now a
  refusal), `describe_policy`'s plan words, `_check_request`'s steady `local`/`fixed`, the plan
  check's `serving` (`_serving_view`, `_ready_minutes`, `_shared_holds`; `plan()`'s `may_borrow`),
  `_price_switches`/`_switch_times`, `check_policy`'s providers/defaults/substitute checks
  (`_check_substitutes`, `_kinds_of`), `check_reserve`, `set_policy`'s switch and steady checks;
  in `advance`, `_mark_gaps`, `_arm_rules`, `_switch_steady` (with `_own_ready`,
  `_rented_base_ready`, `_spent`, `_holds`) and the switched-steady readiness; `now_context` and
  the plan's Now line (now a short line from the workload's own fields); `view`'s query leaving
  substitute answers out of the latency.
- `server/src/gpm_server/supervisor/renting.py`: `steady_targets`, `steady_serving`,
  `bursts_held_back`; `kind_in_force`, `_of_kind_in_force`, `hand_over_steady` (called from the
  pass beside `enforce_burst_budgets`), `burst_kind_of` (the `kind=` given to `rent_one` for a
  burst); the base filtered by the kind in force in `_acquire_dynamically` and the teardown's
  keep rule; `kinds_rented_for`'s `burst` argument.
- `server/src/gpm_server/supervisor/provisioning.py`: a grant's `sources` checked in `grant`, and
  `_sources_refusal` on a create, a plan and a policy change. `provisioning_store.Grant`:
  `sources`, `allowed_sources`, `borrows` (now `may_borrow`). `control.py`'s `create_provisioner`
  refuses `sources` in words: a narrowing silently ignored would allow more.
- `server/src/gpm_server/supervisor/control.py`: `GET /pool/schema/serving-plan`; `serve` in
  `POST /pool/workloads/{name}/policy`; `now_context` in `GET /pool/workloads`.
- `server/src/gpm_server/workload_store.py`: `steady_of`, `Workload.rents_base`; `gaps`,
  `open_gap`, `close_gap`, `steady_switches`, `set_steady_switch`, `armed_rules`,
  `set_armed_rules`, `supervisor_heartbeat`. `db.py`, `SCHEMA`: the `serving_gaps` and
  `plan_rules` tables and their added columns.
- `server/src/gpm_server/config.py`: `WorkloadsConfig.max_reserved_share`.
- `server/src/gpm_server/cli.py`: `gpm workload --serve`, `--serve-example`, `_say_serving`;
  `gpm provisioner --sources`.
- `client/src/gpm_client/`: `serving_plan_schema`, `Workload.set_serve`, `serve=` in
  `plan_workload`/`workload`; the `substitute=` option (sync and async, client-wide and per call),
  `substituted_for` on `Reply`, `Transcript` and `Ranking`, `_SubstitutionNotice`; `localcache`'s
  `x-gpm-substitute` and `x-gpm-substituted-for` in its header lists.
- `server/src/gpm_server/console/static/app.js`: the serving plan builder (toggles, Advanced, JSON
  and Code tabs, `servingReadback`, `changeServingPlan` and its row button, `planOfFields`) and the
  `serve` the form sent; `console.css`'s builder rules. The form sets no bursts now, as before the
  builder: they are set with the command line or the API.
- Docs: workloads.md §14 (now the request options and the route), the live checks of plans,
  reserved workers, the plan builder, a rented plan and the steady switch, threat model T41 and
  T42 (the plan chat's).

## The answer cache (D245, D247, D248)

The pool's answer cache — a transcription, embeddings, a ranking, or any whole answer an app marked
`X-GPM-Cache: use`, kept on the router's disk for a session, sealed under keys derived from the app
key and the session's name — and the SDK's own cache of the same kinds in the app's files
(`cache_dir=`). Its stats and dashboard tab went with it. **Kept:** session affinity (D244, the
other half of `X-GPM-Session`) and the whole-answer waits learned per model and host (D321,
`whole_answer.py`, the log's `whole` column). Wired by hand:

- Whole modules gone: `server/src/gpm_server/router/answers.py` (`AnswerCache`, `Slot`, `Kept`,
  `might`, `wanted`, `fingerprint`, `slot`, `catalog_build`, `SAME_EVERY_TIME`, `NEVER_KEPT`,
  `DECIDING_HEADERS`, `KEPT_HEADERS`) and `client/src/gpm_client/localcache.py` (`LocalAnswers`,
  `PATH_KINDS`, `kind_of`, `wanted`, `STREAMED`).
- `server/src/gpm_server/router/app.py`, `_inference`: after `asks_stream` is read, the lookup
  (`state.answers()`, `state.build_word`, `answers.might`/`wanted`/`fingerprint`/`slot`, the sweep)
  that answered a hit with `X-GPM-Cache: hit`, `X-GPM-Delivery: cache` and `reason="answer_cache"`;
  the `keep` callback, called on a whole answer before it is returned and, for a passed-on answer,
  from `kept_as_it_passes` around `stream()`; `X-GPM-Cache: miss` on both; `cache_said` and the
  `cache` field `record` set; `_token` (the presented key, only the cache derived from it).
- `server/src/gpm_server/state.py`: `RouterState.answers()` (and clearing the folder when turned
  off), `build_word`.
- `server/src/gpm_server/config.py`: `PoolSettings.answer_cache` (`AnswerCacheConfig`).
- `server/src/gpm_server/db.py`: the request log's `cache` column and `RequestRecord.cache`;
  `stats_requests_hourly`/`stats_options_hourly`'s `cache_hits`, `cache_misses`, `ok_cost_usd`.
- `server/src/gpm_server/stats.py`: `_count`'s hit/miss branch (a hit counted as answered, outside
  latency and worker time), `ok_cost_usd`, the query's per-model `saved_for` estimate, and
  `_Accumulator`'s `saved_*` and `_cache_view` (`cache_hits`, `cache_misses`, `cache_hit_rate`,
  `cache_saved_s`, `cache_saved_usd` in `GET /pool/stats`).
- `server/src/gpm_server/supervisor/service.py` (worker measures) and `supervisor/workloads.py`
  (`view`'s latency): the `cache != 'hit'` filter on the request log.
- `server/src/gpm_server/console/static/app.js`: the dashboards' "Answer cache" tab (`DASH_TABS`,
  `dashTiles`, `DASH_COLUMNS.cache`, `dashCharts`, the empty-cache note and the `cache_dir` line).
- `client/src/gpm_client/`: `cache=` on `chat`/`embed`/`transcribe`/`rerank` (sync and async,
  `_cache_header`, `CACHE_USE`/`CACHE_OFF`), `cached`/`cached_locally` on `Reply`, `Transcript` and
  `Ranking` (`_facts`), `cache_dir`/`cache_ttl_s`/`cache_max_mb` on `PoolClient`,
  `AsyncPoolClient`, `pool_transport` and `async_pool_transport` (`_over`, `_kept_locally`);
  `transport.py`'s `CachedTransport`, `AsyncCachedTransport`, `LOCAL` and their streams.
- Docs: app-contract.md's `X-GPM-Cache` rows, supervisor.md's `answer_cache` settings and the
  stats' hits and misses, console-and-control-api.md's dashboard tab and `/pool/stats` fields,
  threat model T47, the client README's answer-cache sections, `examples/same_answer_again.py`.
  The sections above that name `router/answers.py` or `localcache` describe hooks that are
  gone with this one.

## Request options and the request deadline (D201, `X-GPM-Deadline`)

The request options `X-GPM-Priority` (`interactive`/`batch`) and `X-GPM-Keep-On`
(`no_hosted`/`owned`/`any`) — kept by the serving-plans section above in `request_options.py`,
removed now with that module — and the per-request deadline `X-GPM-Deadline`, which bounded a
request's wait for a worker. A request carrying either option is refused, `400
option_not_honoured`, not served where it asked not to be (`router/app.py` `_NOT_HONOURED`, the one
trace kept: it names the two headers). `X-GPM-Deadline` is no longer read; like any `X-GPM-*`
header it never reaches a host. **Kept:** the generic run limit (`X-GPM-Run-Limit-S`,
`run_limits.py`, `max_run_s`, D314/D324), the queue timeout, session affinity (D244), the
whole-answer waits (D321, `whole_answer.py`), `X-GPM-Route` (its stats table renamed
`stats_routes_hourly`), the host's routing tier (`hosts[].priority`), the build residency
`pinned`/`on_demand` (D39, D272, D283 — a loading rule, not a request option), a prepared host's
hold (`hold_until`, supervisor.md §8) and the SDK's own bound on a call (`WITHIN`, D325). Wired by
hand:

- Whole module gone: `server/src/gpm_server/request_options.py` (`OPTIONS`, `DEFAULT_OPTIONS`,
  `OPTION_HEADERS`, `request_options`, `kept_off`, `why_kept_off`).
- `server/src/gpm_server/router/app.py`, `_inference`: the options read from the headers (and `400
  unknown_option`), `logged`'s `priority`/`keep_on`, `kept_off(...)` clearing `hosted_after` and
  `reserve` for a request kept off hosted APIs, `Need.kept_off`, the check that answered `503
  no_allowed_source` at once where the options removed every reachable host (`holds`, `removed`,
  `reachable`); `_parse_deadline`, the `504 deadline_exceeded` on arrival and in the
  `QueueTimeout` branch, `queue_deadline` cut to the deadline (first attempt and after a host lost
  while buffering), and the deadline as a bound on running a lost request again (`host_lost`).
  `_out_of_money_for`, `_no_lease` and `_machine_starting`: a request kept off hosted APIs or
  rented machines was never blamed on them. `GET /pool/status` (both the shared and a workload's
  view): `options`.
- `server/src/gpm_server/router/dispatch.py`: `Need.kept_off` and its two filters in the
  eligibility loop of `acquire`'s candidate list.
- `server/src/gpm_server/db.py`: the request log's `priority` and `keep_on` columns and
  `RequestRecord`'s fields; `stats_options_hourly`'s `priority`/`keep_on` key columns (the table is
  `stats_routes_hourly` now). `stats.py`: `_OPTIONS_KEY` (now `_ROUTE_KEY`), `by=priority` and
  `by=keep_on`. `supervisor/control.py` `GET /pool/stats` and `cli.py` `gpm stats --by`: the two
  values.
- `client/src/gpm_client/`: `OPTIONS`, `_options`, `_honoured_by`, `_option_headers`, the
  `priority=`/`keep_on=` arguments of `PoolClient`, `AsyncPoolClient` and their `chat`, `embed`,
  `transcribe` and `rerank` (`_headers` and the status look it made, `_honoured`),
  `PoolOptionNotHonoured`; `transport.py`'s `FINAL_503` lost `no_allowed_source`.
- Docs: app-contract.md's header rows, `unknown_option`, `no_allowed_source` and
  `deadline_exceeded`, §3's `options` and §5 rule 5 (now: the queue bounds the wait); workloads.md
  §14 (now the route alone); hosts-routing-capacity.md §5; threat model T40 and T15's deadlines;
  on-prem.md's "data that must stay inside"; the client README's request options and
  `X-GPM-Deadline`; the live check `02-request-options` (gone) and `06-hosted-options` (now
  `06-hosted-api`, without its option steps).

## Kept volumes and parking (D116 warm machine, D139 model volumes, D64 parking, D73)

Storage a provider keeps after a host is released (a model volume per workload in a data center,
D139; the warm machine before it, D116), and parking a rented host — stopping it with its disk
kept, restarting it for a lease, a prepared host's `when_ready: park | destroy`, the park limit.
Lite never creates a volume and never stops a host on purpose, so there is nothing left to sweep:
the volume sweep went with them, and the orphan sweep (`list_instances` still lists stopped
instances) destroys any stopped instance under the pool's label as before. A rented host is given
up by destroying it, always. **Kept:** the eviction re-bid on the same machine (`set_bid`,
`start`, `same_machine_rebid`, §6.2), the copy from a sibling (`copy_between`, `model_sources:
[sibling, hub]`), RunPod's pod volume (the pod's own disk, deleted with the pod: `volume_path`,
`storage_least_gb`, `storage_beside_gb`, D300/D365), prepare-a-host with its join and `hold_until`,
and the dead-man timer's `deadman_action: stop`. Wired by hand:

- `server/src/gpm_server/providers/base.py`: `ProviderCapabilities.parkable`, `.volumes`,
  `.volume_reach` and `reach`; `Offer.parked_storage_per_gb_hourly`, `.parked_storage_hourly`,
  `.locations`, `.volume_per_gb_hourly`, `parked_hourly` and the parked line in `priced_for`;
  `VolumeSpec`, `VolumeInfo`, `InstanceSpec.volume`, `Instance.volume_id`, `Instance.location`;
  the `Provider` methods `stop`, `list_volumes` and `delete_volume`; `presentation()`'s
  `volume_price_per_gb_month`/`volume_note`. A plug-in that wants either feature back adds these.
- `providers/fake.py`, `vast.py`, `runpod.py`: the same capabilities and methods; RunPod's network
  volumes (`_volume_data_centers`, `_locations`, `_create_with_volume`, `_network_volumes`,
  `_volume_location`, `_create_volume`, `_after_unclear_volume`, `_delete_new_volume`) and its
  stopped-pod pricing; `create` now goes straight to `_create_pod`.
- `server/src/gpm_server/supervisor/renting.py`: `RentedHost.volume_id`, `volume_reported`,
  `parked_at`, `when_ready`, `drain_then`, and the lease-move accounting only a parked restart used
  (`move_to_lease`, `charges_base`, `reported_spend_total`, `charges_read_estimate` — in the
  published record and adoption too); `park`, `restart_parked`, `restart_idle_parked`,
  `expire_parked`, `_refuse_for_caps_quietly`, `drain(then=)`/`_end_drain` (a drain now always
  ends in `destroy`), the parked branches of `release_unleased`, `connect_late`, `adopt`,
  `handle_evictions`, the timer-less hours check and the acquire idle gate; the volume
  machinery (`sweep_volumes`, `delete_volumes`, `_delete_volume`, `volume_burn` and the
  `also_hourly` burn parameter, `_group_volumes`, `keeps_models`, `_volumes_here`, `_volume_role`,
  `_volume_size`, `_new_volume_hourly`, `_prefer_kept_models`, `_volume_for`, `_record_volume`,
  `_models_kept`, `_volume_news`, `_fill_deadline_s`), volume rows in `held_at`, and the
  parked/volume fields kept beside an offer (`_OFFER_FIELDS_BESIDE`). `prepare()` lost
  `when_ready` and the reuse of a parked host; `_plan_for_unserved` lost `would_restart`.
- `server/src/gpm_server/strategies.py` `decide_teardown`: the `"park"` action. An idle host past
  `idle_minutes` is now `"idle"` (it runs on, and the D64 gate holds) and the overflow gone gives
  `"destroy"`; `tear_down` skips `"idle"` and destroys the rest.
- `server/src/gpm_server/config.py`: `TeardownConfig.max_park_hours` and `park_when_idle`,
  `ProviderConnection.keep_models`, `WorkloadsConfig.keep_models_on_machine`, and `volume`/`warm`
  in `model_sources` — all refused as unknown now.
- `server/src/gpm_server/db.py`: the `workload_volumes` table and its migrations;
  `charges_awaited.charges_base` (and `ledger.py` `await_charges`'s parameter).
  `workload_store.py`: `Volume`, `add_volume`, `volume_state`, `volumes`, `volume_deleted`.
- `supervisor/workloads.py`: the plan's `model_volume`, `volume_burn` in its burn sums, the volume
  deletion at a workload's end and the view's `volumes`. `configplan.py`: the `keep_models` lines
  and the `volume:` rows a provider removal counted.
- `supervisor/control.py`: the `parked` stage and its storage rate in the host view, the volume
  rows in what is rented now, `POST /pool/hosts/{id}/park`, and `when_ready` (anything but
  `join` is refused, 400). `providers_api.py`: `keep_models`, `volume_reach`, `model_volumes`,
  `parked`, `volumes`, the `keep_models` PATCH, the volume check of a replacement credential,
  `_reach`/`_reach_of_type`. `service.py`: volumes in `_records_at`, the parked probe skip.
- `cli.py`: `gpm host prepare --when-ready` and `gpm host park`.
- Console `app.js`/`console.css`: the Park buttons, parked counts, the `parkable`/`volumes`
  capability chips, the Keep-models control (`keepModelsControl`, `setKeepModels`), the park
  tear-down levers, Prepare's *when ready* choice, the model-volume plan rows and the workload's
  volume rows (`VOLUME_STATES`, `volumeLine`).
- Agent: `agent/src/gpm_agent/volume.py` (gone); `modelhub.py`'s volume read and fill in `fetch`
  (it keeps its own `RemoteFile` and `plain_parts`); `engines.py`'s `model_sources` facts
  (`_sources_fact`, `self.sources`) and the volume branches of the Ollama and vLLM pulls.
- Docs: supervisor.md §4–§5.2, §8 (now: a prepared host joins) and §9 (no park rows), the
  configuration sketch's `prepare:`; providers.md §1 `keep_models`, §6's card, §11's stopped pod;
  plugin-interfaces.md's `stop`, `parkable` and `volumes` rows; workloads.md §6 (two ways now);
  host-agent.md's model volume; hosts-routing-capacity.md's `parked` state; threat model T30 and
  T12's volume note; the quickstart's `--when-ready` and keep-models; simulation's parking
  findings and expectations.

## Per-app hosted budgets and provider-account balances (D165 per-workload budgets, D188)

Two things went. **Per-app hosted budgets**: each workload's own hosted budget (`bursts.hosted.budget`,
held per workload by the router), a provisioning key's hosted ceilings (`hosted_per_day`,
`hosted_per_month`) and the pool's cap on programs' hosted commitments
(`provisioning.max_hosted_per_day`). **Provider-account balances** (D188): reading what is left in
a hosted API's or rented account's money from the provider (OpenRouter's credits, DeepSeek's
balance, a plug-in's `reports_balance`), typing one on a card, counting it down from the pool's
spend, taking a hosted API out of routing at $0 and refusing to rent on an account that would not
cover an hour. Nothing safety-relevant rested on the balances — they were a convenience ahead of
the provider's own refusal; spending stays bounded by leases and their dollar caps, the burn cap,
and the hosted budget below. **Kept, and now the only hosted bound:** the pool's hosted budget
(`pool.bursts.hosted.budget`, per request/day/month), which **every** hosted answer — the shared
workload's and every workload's — is held against before it is sent (D166), and without which no
hosted API is reached at all (safe by default). A workload's `bursts.hosted` stays as an opt-in
(`after_s`, `reserve_max_tokens`; a `budget` in it is refused as unknown), and so do hosted-alone
workloads (`parallel: 0`) — for the operator's own workloads only: a program's workload never
reaches a hosted API (its hosted burst, `parallel: 0` and a grant's hosted dollars are refused),
so a provisioning key still cannot commit any spending beyond its grant and the pool's daily cap.
Rented bursts (inside the lease) are untouched; the provider out-of-money state (D164) and `account()`'s
credit are kept. Wired by hand:

- `server/src/gpm_server/hosted_balances.py`, `supervisor/balances.py`, `supervisor/balances_api.py`
  (gone): the readers, the `Balances` service and `GET/POST/PUT/DELETE /pool/balances…`.
- `server/src/gpm_server/supervisor/service.py`: `Supervisor.balances`, its `pass_once()` after the
  publish in each pass and its `aclose()`.
- `supervisor/control.py`: `register_balances`; the balance in `funds_restored` and in
  `/pool/spending`'s providers; the per-workload rows of `/pool/spending`'s `hosted.budgets` (one
  row now, the pool's, counting every workload's answers); `max_hosted_per_day` in
  `/pool/provisioners`; a grant's `hosted_per_day`/`hosted_per_month` (refused now, 400).
- `supervisor/hosted_api.py`: `balance` in the hosted card view, `balances.fresh()` in `/pool/hosted`,
  `balances.forget` on removal. `providers_api.py`: `balance`, `balance_refusal` in the connection
  view, the balance read on `?fresh=true`, `balances.forget` on removal.
- `supervisor/renting.py` `Fleet`: `balances`, `_balance_said`, `balance_refusal`,
  `_say_balance_refusal`; their calls in the re-bid of an evicted host, before the market search in
  `rent_one` (the `affordable` connections it narrowed the search to) and per offer.
- `server/src/gpm_server/hosted_presets.py`: `HostedPreset.balance_url`, `.balance_format`,
  `.balance_note`. `providers/base.py`: `ProviderCapabilities.reports_balance` (and Vast's and
  RunPod's declarations).
- `server/src/gpm_server/db.py`: the `provider_balances` table; `hosts.balance_out` /
  `balance_out_at`, `HostRow.balance_out*`, `HostTable.mark_balance`. `models.py`:
  `Host.out_of_funds_by_balance`; `router/registry.py` `_follow_balance`; `router/app.py`'s
  "balance read at nothing" in `_out_of_money_for`. `stats.py`: `_balance_moments` and the rows
  pruning kept for a balance's countdown.
- `server/src/gpm_server/router/budgets.py` `HostedBudgets`: keyed by workload before; one account
  now (`hold(budget, amount)`, `left(budget)`, `Hold` without `workload`). `state.py`:
  `hosted_burst_for` returns a workload's `WorkloadHostedBurst` (none for a program's workload) and
  `hosted_budget` is the pool's; `router/app.py`'s `reserve` holds against `state.hosted_budget`,
  and `_budgets_of` (a workload's `budgets` in its status and the provisioning workload view) went.
- `server/src/gpm_server/config.py`: `WorkloadHostedBurst` (new, no `budget`);
  `ProvisioningConfig.max_hosted_per_day` (refused as unknown). `provisioning_store.Grant`:
  `hosted_per_day`, `hosted_per_month`. `supervisor/provisioning.py`: `_hosted_committed`,
  `_hosted_refusal`, the hosted figures in `usage`; `_no_hosted` and the `parallel: 0` refusal in
  `_request` are new. `supervisor/workloads.py` `check_policy`: a hosted burst needs the pool's
  hosted budget.
- `cli.py`: `gpm balance`; `gpm workload … --hosted-per-day/--hosted-per-month/--hosted-per-request`
  (now `--hosted` and `--hosted-after`); `gpm provisioner create --hosted-per-day/--hosted-per-month`.
- Console `app.js`: `balanceLine`, `balanceDialog`, `BALANCE_SOURCE`, the balance and *not renting*
  rows on provider and hosted cards, the `reports_balance` capability chip, the balance API calls;
  per-workload budget rows and wording on Spending, prices and Hosted budget.
- Client SDK `workloads.py`: `Workload.hosted_budget()`, `Workload.budgets()`, hosted bursts and
  `parallel=0` in the docs (a program's workload has none).
- Docs: providers.md §12 (gone) and the balance on the cards; plugin-interfaces.md's
  `reports_balance`; supervisor.md's *Account balance* row and its pruning notes; hosts-routing's
  balance at $0; console-and-control-api.md's balance endpoints, CLI verb and Spending row;
  workloads.md §11 and §13; app-contract.md's budget wording; hosted-apis.md; the quickstart's
  `gpm balance`; writing-a-plugin.md; threat model T36's balance address; the client README.

## Several models per host and make-room (D89 `all`, D96, D118 together, D128, D273, D274)

Lite holds **one model per host**: a machine host (`local`, `fixed-remote`) holds the one model its
`models` names, or the first of the set it can serve; naming more is refused at load in words, and
the hosts between them must hold the whole set. A rented machine is bought for one model (D94),
and a model profile names exactly one. A workload of several models rents a group of hosts per
model. **Kept:** a model's alternative builds in the catalog (a host holds its first usable build),
per-model residency (`{name, residency}`, D39/D272/D283 — a host's one model may be on demand),
hosted APIs serving several models, profiles with `split_across_cards`, `profile_images` and
`profile_engine_options`, the router in front of one copy per card (D107), out-of-service
unloading (D306, through the engine, not a verb), and the router's `does_not_fit` log line with its
memory figures (D261). Wired by hand:

- `server/src/gpm_server/config.py`: `PoolSettings.models_per_host` and `make_room`
  (`MakeRoomConfig`), `RentedConfig.engine_proxy` — refused as unknown now;
  `PoolConfig.models_held_by` (the `all` branch), `_declared_models_are_in_the_set` (the
  `all`-mode refusals; the one-model refusal is new), `_every_model_is_held_by_somebody` (ran only
  for `declared` or profiles), `_engine_can_hold_what_the_pool_asks` (gone),
  `_hosts_can_serve_what_they_are_asked_for` (the whole-set branch), `_rented_models`;
  `RentedConfig._profiles_are_whole` (the one-model refusal is new).
- `server/src/gpm_server/supervisor/make_room.py` (gone): `RoomMaker`; `supervisor/service.py`
  `Supervisor.room`, `_room_task`/`_make_room` started in `start` and cancelled in `aclose`, and
  `room.note_loaded()` after each pass's agent asks; `supervisor/agents.py` `unload_model`.
  `refusal_figures.py`: `read` and `shortfall` (only make-room read the log's figures back).
- Agent: the `models/unload` verb in `app.py` (protocol 1 and 2 routes, `_models`' `unload` act),
  `ModelWork.unload` in `models.py`; `engines.py` `OllamaFacts.unload`'s freed-memory count
  (`_sizes_on_disk`, the footprint read) — the unload itself stays for out of service.
  `models.py` `apply`: the one-model refusal now holds for every engine, not only those that
  `serves_one_model`.
- `server/src/gpm_server/engines/*.py` `default_start_command`: the `proxy` parameter (vLLM's
  `--proxy`); `agent/src/gpm_agent/vllm_launch.py` `launch(proxy=)` and `--proxy`;
  `vllm_server.py` `launcher_argv`'s `--proxy` for a set of several.
- `server/src/gpm_server/supervisor/renting.py` `Fleet`: `one_model_per_host` and
  `hosts_hold_part_of_the_set` (always true now), `proxy_for`, `rented_models`' `all` branch,
  `models_for_new_host` and `machine_for_model` (the whole rented set on one machine),
  `last_host_serving` (now for a workload's hosts only; its `but_not`), the D118/D128 group split
  (`split_fits_on`, `widen_while_short` and its call, the `split_unfit` refusal and
  `_said_unfit`, the launch room for a wider split, `fixed_workers` from a group's split,
  `capacity_on`'s mix of several models, `workers_for`'s split line). `service.py`
  `_rented_variants_of`'s `one_model_per_host` gate and `_rented_models`.
- `server/src/gpm_server/workloads.py`: `Split`, `split_together`, `split_short`, `split_fits`,
  `Placement`, `PLACEMENT_TIE`, `choose_placement`. `workload_store.py`: `Group.caps`, `caps_now`,
  `shares`, `Workload.placement`, `Workload.cap`, `WorkloadStore.set_caps_now`; `db.py`: the
  `workloads.placement` column. `supervisor/workloads.py`: `WorkloadRequest.placement`,
  `PLACEMENTS`, `parse_targets`' placement (a request carrying one is refused now), the plan's
  `placement`/`placements` and the pricing of `together`, `_price`'s several-models branch, the
  models-per-host note, `cap_per_host` in the answers view. `router/app.py` `_cap_of` and
  `router/dispatch.py` `Need.cap` with its filter in `acquire`.
- `supervisor/control.py`: the engine view's `proxy`/`models_per_host`, `PATCH
  /pool/config/engine`'s `placement` (now `rented_models`) and its host rewrites, the model add's
  switch to `declared`, the profiles write's `engine_proxy`, the directory view's `placement`,
  the host-models view's `models_per_host`/`edits` and `PUT …/models`' `models_per_host_all` and
  whole-set branches (a list of one now, `one_model`). `renting_setup_api.py`: `models_per_host`
  in the view and the `all` branch of the setup.
- `cli.py`: `gpm workload --placement` and the plan's placements and split lines. Client SDK
  `workloads.py`: `placement=` on `plan_workload`, `workload` and `_body`.
- Console `app.js`: the profile card's one/several choice (`shape`) and the several-model paths of
  `hold` and `finderSources`; `profilesFromStatus`' whole-set profile; the engine panel's model-set
  line; the renting setup's whole-set wording; the host-models panel's whole-set mode (`wholeSet`,
  Take off), now "Choose another model…"; the workload form's Placement field
  (`PLACEMENT_LABELS`, `PLACEMENT_HINTS`) and the plan's placement rows and split lines; the
  workload table's together/apart words and per-host share.
- Docs: hosts-routing-capacity.md §3 and §3.1, supervisor.md §3.3 (make room, gone), host-agent.md's
  unload verb and the router of several models, plugin-interfaces.md's `serves_one_model` and
  `--proxy`, console-and-control-api.md's profile card, host models and workload form, workloads.md
  §12, the quickstarts, models-beyond-chat.md, several-engines.md; examples/pool-beyond-chat.yaml,
  examples/pool-two-engines.yaml and server/examples/pool.yaml (one model per host).

## On-prem sources (S26 stage 1, D333)

Lite's agent fetches from the **public sources** only: the model hub, PyPI and GitHub's releases
API (and Ollama's registry, which never had a mirror). Its settings name no mirror, CA file or
proxy: `hub_endpoint`, `package_index`, `releases_api`, `ca_file` and `https_proxy` are refused as
unknown when the settings load. **Kept:** the environment overrides that predate S26 and that the
tests point at stand-ins — `HF_ENDPOINT` (`modelhub._endpoint`), `GPM_PYPI_INDEX`
(`vllm_install.index_arguments`, an index or a directory of wheels for a locked set) and
`GPM_GITHUB_API` (`installs`) — the hub's token (`hub_token_file`, `HF_TOKEN`, D307), the pool's
own TLS and clients' CA file (D368), the agent's own listener TLS, and
`examples/hosts-from-inventory.py`. Wired by hand:

- `agent/src/gpm_agent/sources.py` (gone): the five settings' checks (`problem`, `ca_problem`),
  `apply` (each setting into the agent's environment as it starts, `NO_PROXY` beside a proxy),
  `fetch_environment`, `pip_arguments`, and setup's `settle`/`reach`/`needed`.
- `agent/src/gpm_agent/settings.py`: the five `Settings` fields, their checks in `Settings.check`,
  and `as_file` leaving them out when unset.
- `agent/src/gpm_agent/cli.py`: `_init`'s source check before the settings are written
  (`--hub-endpoint`, `--package-index`, `--releases-api`, `--ca-file`, `--https-proxy`,
  `--check-sources`, `--no-check-sources`, `_source_options`); `_serve`'s `sources.apply` before
  the app starts; the `gpm-agent sources` verb (`_sources`).
- `agent/src/gpm_agent/ollama_server.py` `OllamaServer.environment`: the proxy, `NO_PROXY` and
  CA file given to the Ollama server for its pulls (`sources.fetch_environment`).
- `agent/src/gpm_agent/vllm_install.py` `index_arguments`: pip's `--cert` and `--proxy` beside an
  index address; `agent/src/gpm_agent/whisper_build.py`: `cmake_index` and `pip_argv(index=)`
  (cmake from the named index, with the CA file and proxy).
- `tests/conftest.py`: the `_no_public_sources` fixture.
- Docs: docs/on-prem.md's "Each server's agent: its sources" (the guide is trimmed to the pool's
  side), host-agent.md's "Where it fetches from" and the settings table.

## Workload client certificates (D117 `certs`, mTLS for workload keys)

Lite's workloads are reached with their key alone, over the pool's TLS. The pool has no client
CA: `listen.client_ca_certfile` (it existed only so the router could check a workload's
certificate — the listener never gated anything else on it), `provisioning.client_ca_certfile`
and `client_ca_keyfile` are refused as unknown; a grant naming `certs` is refused by
`POST /pool/provisioners`, and a create sending `csr` is refused by the supervisor, so a
requirement is never silently dropped. **Kept:** the pool's own HTTPS (D368, `tls.py`, which still
uses `cryptography`), the agent's listener TLS, the SDK's `verify=` / `GPM_CA_FILE` for a pool's
private CA, and a host transport's own `client_cert` (`TransportConfig`, the router dialling an
engine). Wired by hand:

- `server/src/gpm_server/certs.py` (gone): `make_ca`, `ClientCA` (`public_key_of`, `sign` — only
  the public key taken, subject/usage/validity the pool's), `load_ca` (key permission check, same
  CA as the listener's), `fingerprint`.
- `server/src/gpm_server/router/peer.py` (gone): `peer_certificate_protocol`, a uvicorn HTTP
  protocol copying the verified peer certificate into `request.state.peer_cert`.
- `server/src/gpm_server/cli.py`: `listener_options` (`ssl_ca_certs`, `CERT_OPTIONAL` and the
  peer protocol when a client CA was set); `gpm ca create` (`_ca`); `gpm provisioner create --certs`.
- `server/src/gpm_server/router/app.py`: `_peer_certificate_matches` and its check in the proxy
  path after the workload key is matched (`403 client_certificate_required`).
- `server/src/gpm_server/supervisor/workloads.py` `Workloads.create`: the `csr`/`ca` arguments
  (read before anything opens, signed after the lease, the workload ended if signing failed) and
  the fourth return value (the certificate); `extend`: no hours added past a certificate's hours.
- `server/src/gpm_server/supervisor/provisioning.py`: `Provisioning.ca` (loaded at the
  supervisor's start in `service.py`), the grant's `certs` checks in `grant`, `_create`'s `csr`
  handling and `_made`'s `certificate`/`ca`; `_plan`'s cache key leaving `csr` out.
- `server/src/gpm_server/provisioning_store.py` `Grant.certs`; `workload_store.py`
  `Workload.cert_fingerprint` and `set_cert_fingerprint`; `db.py`: the `workloads.cert_fingerprint`
  column.
- `server/src/gpm_server/config.py`: `ListenConfig.client_ca_certfile` (and its needs-TLS check),
  `ProvisioningConfig.client_ca_certfile`/`client_ca_keyfile`.
- `server/src/gpm_server/supervisor/control.py` `create_provisioner`: `certs` among a grant's fields.
- Console (`app.js`): the provisioning-key form's "Client certificate" select and the keys
  table's "Access" column.
- Client: `gpm_client/workloads.py` `_certificate_request`, `workload(certs=True)` (key pair,
  signing request, the signed certificate loaded into the workload's TLS context from a
  user-only temporary directory removed at `end()`); the `certs` extra (`cryptography`) in
  `client/pyproject.toml`.
- Docs: workloads.md's "Client certificates" (provisioning), threat model T25 and T22's
  certificate clause, client README's "Client certificates".

## Kept in the core on purpose

- `engines/base.py`'s `SAID_ONLY_INPUTS`, `ENGINE_SAID_INPUTS` and `CATALOG_SAID_INPUTS` (empty),
  with their rules in `catalog.takes`/`select_variant` and `state.py`, and the router's
  `InvalidField` handling (`400 invalid_field`): generic hooks an engine plug-in that reads a new
  input, or checks a request field, would use.
- The request-kind tables, the engine/provider/strategy protocol methods and the `gpm.engines`
  entry points: the plug-in surface.
- The transport's `WITHIN` and `UNSENT_ONLY` request extensions (D325) in the client: generic
  per-request options a client add-on sets.
- The agent's desired set as a tuple (`ModelWork.desired.tags`): it is the wire format's `tags`
  list, and an empty set (hold nothing) is as meaningful as a set of one; the agent refuses more
  than one (`one_model_only`).
- `workload_store.Group.models` as a tuple of one: it is the same shape as `RentedHost.models`, the
  group key (`group_key`) every demand, stop and hold is keyed by, and the stored and API shape of
  a workload's groups. Making it one model is a refactor across renting, workloads and the
  control API, not a removal of dead code.
