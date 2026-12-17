"""The router: the only process in the request path. Nothing slow or blocking belongs here.

It passes requests through in the engine's own API, rewriting the model field and nothing else,
and adds the small pool dialect described in docs/spec/app-contract.md §2.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import math
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Mapping, Optional

import anyio
import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.requests import ClientDisconnect

from .. import (
    refusal_figures,
    run_limits,
    translate,
    whole_answer,
)
from ..catalog import carried_words
from ..config import ANY_INPUT, ConfigError, PoolConfig, load_config
from ..contract import CONTRACT_VERSION
from ..db import Database, RequestRecord
from ..directory import read_directory
from ..engines import (
    AmbiguousField,
    BadUpload,
    InvalidField,
    MediaNotInline,
    RequestFacts,
    anthropic_api,
    facts_of,
    kind_of_path,
    openai_api,
    rewrite_of,
)
from ..engines.anthropic import AnthropicHostedEngine
from ..engines.hosted import said as provider_words
from ..engines.thinking import says_thinking, with_thinking
from ..hosted_presets import preset_for
from ..keys import match, verify
from ..models import HostState
from ..provisioning_store import HashTaken
from ..state import RouterState, open_database
from . import affinity
from .browser import ConsoleOrigin
from .budgets import period_starts
from .dispatch import Assignment, BudgetSpent, Need, NoEligibleHost, NoReadyHost, QueueTimeout

#: How much of a response's end is held to read the engine's own counts out of it (D67).
_USAGE_TAIL_BYTES = 4096
#: Requests a provisioning key may make a minute (D117): each may cost a market search.
REQUESTS_PER_MINUTE = 20

log = logging.getLogger("gpm.router")

#: Never forwarded upstream: hop-by-hop headers, the app's own credentials, and anything the
#: transport recomputes.
_DROP_UPSTREAM = frozenset(
    {
        "host",
        "authorization",
        "content-length",
        "accept-encoding",
        "connection",
        "keep-alive",
        "transfer-encoding",
        "te",
        "trailer",
        "upgrade",
        "proxy-authorization",
        "proxy-authenticate",
        # The pool's key, as Anthropic's SDK may send it: it never leaves the pool (S12).
        "x-api-key",
        # An app's own Google key: never in place of the host's (D231).
        "x-goog-api-key",
    }
)

#: Never copied back to the client: hop-by-hop headers and ones the server regenerates.
_DROP_DOWNSTREAM = frozenset(
    {
        "connection",
        "keep-alive",
        "transfer-encoding",
        "te",
        "trailer",
        "upgrade",
        "date",
        "server",
    }
)

_RETRY_AFTER_S = {
    "queue_timeout": 5,
    "preparing": 10,
    "hosts_unreachable": 30,
    "no_eligible_host": 30,
    # A workload whose own hosts are still coming up, and which may not borrow (D115).
    "workload_preparing": 30,
    # A machine the shared lease rents for the model is being rented or started (D315): minutes,
    # and an app still waiting asks again within the minute the supervisor counts asking over.
    "machine_starting": 30,
    # Nothing will serve this until an operator acts: the SDK stops unless told to wait, and then
    # an operator's lease and a machine's start take minutes, not seconds.
    "no_lease": 60,
    # The router is holding as many request bytes as it allows (D144): uploads finish quickly.
    "uploads_full": 5,
}

#: A body larger than this is read in a worker thread, never on the event loop every stream in
#: flight shares (D144).
_READ_OFF_LOOP_BYTES = 1_000_000

#: Request headers that would narrow where a request may go, which this pool does not honour: a
#: request carrying one is refused (`400 option_not_honoured`) rather than served where it asked
#: not to be — an app meaning to stay off hosted APIs or rented machines must never travel as if
#: it had not asked.
_NOT_HONOURED = ("x-gpm-keep-on", "x-gpm-priority")

#: How much past a whole answer's run limit its read waits (D321): the limit ends the run itself
#: (D314), so the answer given is `run_limit_exceeded`, never the read's `generation_timeout` racing it.
_PAST_THE_RUN_LIMIT_S = 5.0
#: How much past the router's own end an engine the pool runs is told it may run (D324): the router
#: gives up first, so its answer — naming its wait and where it came from — is the one given, and its
#: close ends the engine's run (D312); the engine's own end is only for where that close never
#: reaches it.
_ENGINE_PAST_THE_ROUTER_S = 5.0


def _engine_run_limit(run_limit: Optional[float], wait: whole_answer.Wait, stream: bool) -> str:
    """How long a request may run on an engine the pool runs, as the pool tells it in
    `X-GPM-Run-Limit-S` (D324) — in place of the engine's own deadline, which is only for a pool that says nothing. The router's own
    end and a little more: a run limit set on the host or the model (D314, D321), on a stream too;
    else, for a whole answer, its wait — learned on this host, learned elsewhere, or its first run;
    else `none`, the engine's longest, for a stream, which the router bounds by its silence and
    never by a total. Whole seconds, rounded up; `none` (an engine's 7 days) where that would be more."""
    if run_limit is not None:
        ends = run_limit
    elif stream:
        return "none"
    else:
        ends = wait.seconds
    if not ends + _ENGINE_PAST_THE_ROUTER_S < run_limits.MOST_S:  # past an engine's most, or unbounded
        return "none"
    return str(math.ceil(ends + _ENGINE_PAST_THE_ROUTER_S))


@dataclasses.dataclass(frozen=True)
class Identity:
    """Who a request is from, as its key says (D115, D117, D193): the shared workload (an app key —
    the configured one, or a named one, whose app is `app`), one workload (its `gpmw_` key), or a
    program's provisioning key (`gpmp_`), which asks for workloads and never for a completion."""

    workload: Optional[str] = None
    provisioner: Optional[str] = None
    #: The app a named app key was made for (D193); None for the configured app key.
    app: Optional[str] = None


def _prepared(engine: Any, path: str, content_type: str, body: bytes, tag: str,
              thinking: Optional[str]) -> tuple[str, bytes]:
    """The body as the host gets it: its model named, and the build's thinking default added
    where the request says nothing of its own (D187)."""
    content_type, body = rewrite_of(engine, path, content_type, body, tag)
    if thinking is not None:
        body = with_thinking(getattr(engine, "name", ""), path, body, thinking)
    return content_type, body


def _identity(state: RouterState, request: Request) -> Optional[Identity]:
    """The request's workload, by its key — or None when the key reaches nothing. An app key is
    the shared workload's; a workload key is its workload's while it has not passed its time."""
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        # Anthropic's SDK sends its key as a bearer; an older client of that format sends it as
        # `x-api-key`, which reaches the same keys and never leaves the pool (S12).
        token = (request.headers.get("x-api-key") or "").strip()
        if not token:
            return None
    if verify(token, state.app_hashes):
        return Identity()
    # A named app key (D193): the shared workload's, exactly as the app key is, with a name.
    app = match(token, state.registry.app_keys)
    if app is not None:
        return Identity(app=app)
    now = time.time()
    reach = match(token, state.registry.provisioners)
    if reach is not None:
        if reach.expires_at is not None and reach.expires_at <= now:
            return None
        return Identity(provisioner=reach.name)
    grant = match(token, state.registry.grants)
    if grant is None or (grant.not_after is not None and grant.not_after <= now):
        return None
    return Identity(workload=grant.workload)


def _workload_prefix(path: str) -> tuple[Optional[str], str]:
    """`/w/<name>/rest` → (name, `/rest`); any other path → (None, path)."""
    if not path.startswith("/w/"):
        return None, path
    name, _, rest = path[3:].partition("/")
    return name, "/" + rest


class ClientGone(Exception):
    """The client disconnected while its request was still queued."""


class RunLimitPassed(Exception):
    """A run passed its model's limit (D314): its request to the engine is ended, as a caller that
    goes ends it (D312), so the engine stops within its step."""


#: Reads a request in Anthropic's format where no engine of this pool serves it natively — it is
#: then translated for every host (S12). The engines that do serve it read it the same way.
_ANTHROPIC_READER = AnthropicHostedEngine()


async def _who(state: RouterState, request: Request) -> Optional[Identity]:
    """The request's identity, as `_identity` — and where its key reaches nothing yet, after one
    look at the keys again: a workload's or a named app's key works from the moment the control
    API answers with it."""
    who = _identity(state, request)
    if who is None and (request.headers.get("authorization") or request.headers.get("x-api-key")):
        await state.registry.catch_up()
        who = _identity(state, request)
    return who


def _no_capacity(reason: str, detail: Optional[str] = None, provider: Optional[dict[str, Any]] = None) -> JSONResponse:
    retry_after = _RETRY_AFTER_S.get(reason, 30)
    content: dict[str, Any] = {"error": "no_capacity", "reason": reason, "retry_after_s": retry_after, "detail": detail}
    if provider is not None:
        # What the hosted API last said when it would not take the request (D223's follow-up).
        content["provider"] = provider
    return JSONResponse(
        status_code=503,
        content=content,
        headers={"Retry-After": str(retry_after), "X-GPM-Contract": CONTRACT_VERSION},
    )


def _error(status_code: int, error: str, reason: Optional[str] = None, detail: Optional[str] = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": error, "reason": reason, "detail": detail},
        headers={"X-GPM-Contract": CONTRACT_VERSION},
    )


def _upstream_headers(request: Request) -> dict[str, str]:
    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in _DROP_UPSTREAM and not key.lower().startswith(("x-gpm-", "x-goog-"))
    }
    # Identity encoding keeps the response bytes — and its Content-Length — exactly as the
    # engine produced them, which is what passthrough fidelity means.
    headers["accept-encoding"] = "identity"
    return headers


def _max_tokens(content_type: str, body: bytes) -> Optional[int]:
    """The most a request asks to generate (`max_tokens`, or `max_completion_tokens`), where it
    says — what its worst case is reserved for (D166)."""
    if "json" not in (content_type or "application/json").lower():
        return None
    try:
        request = json.loads(body)
    except ValueError:
        return None
    if not isinstance(request, dict):
        return None
    for key in ("max_completion_tokens", "max_tokens"):
        value = request.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


#: Bytes of a request taken for a token, at most — counted generously, so the worst case held
#: is never less than what the provider charges for the prompt (D166).
_BYTES_PER_TOKEN = 3
#: Audio bytes a second, at least, for a recording's length where its build is priced per minute.
_AUDIO_BYTES_PER_S = 16_000
#: The most tokens a picture sent in a chat request may count as, at least: a picture of a hundred
#: bytes is still a tile or more to the provider (258 to 1 120 tokens at Gemini, up to 1 105 at
#: OpenAI's high detail), which a hold counting bytes would miss.
_TOKENS_PER_PICTURE_SENT = 3000


def _worst_case(price: Any, request_bytes: int, most_out: int, facts: Optional[RequestFacts] = None,
                engine: Any = None) -> float:
    """What a hosted request could cost at most: its whole body as input, and all it may generate."""
    if price.per_minute is not None:
        return price.per_minute * max(1.0, request_bytes / _AUDIO_BYTES_PER_S / 60)
    # Each picture sent counts as at least a tile or more, however few its bytes (D231).
    sent = facts.pictures_in * _TOKENS_PER_PICTURE_SENT if facts is not None else 0
    return price.most_for_input(request_bytes // _BYTES_PER_TOKEN + 1 + sent) + price.of(0, 0, most_out)


def _charge(state: RouterState, assignment: Assignment, tail: bytes, path: str = "",
            facts: Optional[RequestFacts] = None) -> dict[str, Any]:
    """What a hosted answer cost, from its own counts at its build's price — or its whole hold
    where it said none (D166): `tokens_in` and `cost_usd` for the request log. Counting a
    prompt's tokens costs nothing anywhere."""
    if path in anthropic_api.FREE_PATHS:
        return {"cost_usd": 0.0, "tokens_in": None}
    engine = state.engine_of(assignment.host)
    counts = engine.counts(tail) if hasattr(engine, "counts") else None
    price = state.price_of(assignment.variant.tag)
    if counts is None or price is None or price.per_minute is not None:
        return {"cost_usd": assignment.hold.amount, "tokens_in": counts[0] if counts else None}
    prompt, cached, completion, *written = counts
    cost = price.of(prompt, cached, completion, written[0] if written else 0)
    # Sound heard, where the answer counts it apart (Gemini's), at its own price (D232): the hold
    # where the build names none — it counts the recording's bytes, far above its tokens.
    audio_of = getattr(engine, "audio_tokens_in", None)
    audio = audio_of(tail) if audio_of is not None else 0
    if audio:
        if price.audio_input is None:
            return {"cost_usd": assignment.hold.amount, "tokens_in": prompt}
        cost += audio * max(0.0, price.audio_input - (price.input or 0.0)) / 1e6
    return {"cost_usd": cost, "tokens_in": prompt}


def _out_of_money_for(state: RouterState, need: Need) -> Optional[dict[str, Any]]:
    """Where the only hosts left for a request are hosted APIs out of money: the first of them as
    the app is told it — `{host, status, message, detail}` — with the provider's own words. None
    where any other reason left no host."""
    def might_serve(host: Any) -> bool:
        # The dispatcher's own reasons a host could never take this request, its money aside: a
        # provider the request may not use is never blamed for being out of money.
        if host.state is not HostState.READY or state.dispatcher.variant_for(host, need) is None:
            return False
        if need.engines and host.engine not in need.engines:
            return False
        if host.hosted:
            return need.hosted_after is not None and need.reserve is not None
        return host.workload in (None, need.workload)

    holders = [host for host in state.hosts if might_serve(host)]
    broke = [host for host in holders if host.hosted and host.out_of_funds is not None]
    if not broke or len(broke) != len(holders):
        return None
    host = broke[0]
    message = provider_words(host.out_of_funds.encode("utf-8", "replace")) or "it answered that it is out of money"
    since = datetime.fromtimestamp(host.out_of_funds_at, timezone.utc).strftime("%Y-%m-%d %H:%M UTC") \
        if host.out_of_funds_at else "earlier"
    others = f" (and {len(broke) - 1} more)" if len(broke) > 1 else ""
    return {"host": host.host_id, "status": None, "message": message,
            "detail": (f"the hosted API {host.host_id!r}{others} that serves {need.model!r} is out of money since "
                       f"{since}: {message}. Nothing is sent to it until an operator adds credit and says so "
                       "(Money is back, on its card)")}


def _translating(state: RouterState, path: str) -> frozenset[str]:
    """The engines that serve this OpenAI path by translating it to their provider's own format
    (D231) — never one that serves it natively."""
    return frozenset(name for name, candidate in state.engines.items()
                     if getattr(candidate, "translates", None) is not None and candidate.translates(path)
                     and path not in candidate.inference_paths())


def _provider_paths(state: RouterState, host: Any) -> Optional[dict[str, str]]:
    """Where a hosted host's provider serves a path elsewhere, from the preset its URL matches
    (S21, the preset's `paths`)."""
    config = state.registry.host_config(host.host_id)
    base_url = getattr(getattr(config, "transport", None), "base_url", None)
    found = preset_for(base_url or "", host.engine) if base_url else None
    return dict(found.paths) if found is not None and found.paths else None


def _retry_after(headers: Any, default: float = 5.0) -> float:
    try:
        return min(300.0, max(0.5, float(headers.get("retry-after") or default)))
    except ValueError:
        return default


class _UsageFrameFilter:
    """Removes from a stream the usage chunk the pool asked for and the app did not (D166):
    frames are passed on whole, as they complete, and nothing else changes."""

    def __init__(self, is_usage: Any) -> None:
        self.is_usage = is_usage
        self.pending = b""

    def feed(self, chunk: bytes) -> bytes:
        self.pending += chunk
        out = bytearray()
        while b"\n\n" in self.pending:
            frame, self.pending = self.pending.split(b"\n\n", 1)
            if not self.is_usage(frame):
                out += frame + b"\n\n"
        return bytes(out)

    def flush(self) -> bytes:
        rest, self.pending = self.pending, b""
        return rest


def dropped_header(names: Any) -> str:
    """What was dropped, as a header can carry it. The names come from the request — its own keys,
    and its values as `repr` writes them — so anything but printable ASCII is written `?`: a line
    break would end the header, and a character beyond Latin-1 cannot be sent in one at all; either
    would fail the answer after its host had made it (and been paid for it)."""
    said = "; ".join(str(name) for name in names)
    return "".join(c if " " <= c <= "~" else "?" for c in said)[:1000]


#: An engine's refusal read for the request log: at most this much of its answer.
_REFUSAL_BYTES = 64 * 1024


def engine_refusal(status: int, body: bytes) -> dict[str, str]:
    """Why an engine refused, for the request log (D261): its error's code as `reason`, where it
    is a code (`does_not_fit`), and its memory figures as `detail`, written here from numbers alone.
    The engine's own words are never kept: they may repeat what the app sent."""
    if status < 400 or not body or len(body) > _REFUSAL_BYTES:
        return {}
    try:
        error = json.loads(body).get("error")
    except (ValueError, AttributeError, RecursionError):
        return {}
    if not isinstance(error, dict):
        return {}
    said: dict[str, str] = {}
    code = error.get("type")
    if isinstance(code, str) and 0 < len(code) <= 40 and code.replace("_", "").isalpha() and code.isascii() \
            and code.islower():
        said["reason"] = code
    figures = refusal_figures.written(error.get("memory"))
    if figures:
        said["detail"] = figures
    return said


def _downstream_headers(
    upstream: httpx.Response,
    assignment: Assignment,
    wait_s: float,
    delivery: str = "stream",
    attempts: int = 1,
    cost: Optional[str] = None,
    translation: Any = None,
    route: Optional[str] = None,
    affinity: Optional[str] = None,
) -> dict[str, str]:
    headers = {
        key: value for key, value in upstream.headers.items() if key.lower() not in _DROP_DOWNSTREAM
        # A translated answer is not the bytes the host sent: its length is its own (S12).
        and not (translation is not None and key.lower() in ("content-length", "content-encoding"))
    }
    if translation is not None:
        headers["X-GPM-Translated"] = f"{translation.target_path} -> {translation.source_path}"
        if translation.dropped:
            # Dropped only because the app asked for it (`X-GPM-Unsupported: drop`), and said here.
            headers["X-GPM-Dropped"] = dropped_header(translation.dropped)
    headers["X-GPM-Served-Model"] = assignment.variant.tag
    headers["X-GPM-Host"] = assignment.host.host_id
    headers["X-GPM-Runtime-Class"] = assignment.variant.runtime_class
    headers["X-GPM-Wait-S"] = f"{wait_s:.3f}"
    headers["X-GPM-Contract"] = CONTRACT_VERSION
    headers["X-GPM-Delivery"] = delivery
    headers["X-GPM-Attempts"] = str(attempts)
    if route is not None:
        # Where the answer came from (workloads.md §14): `steady/rented`, `until_ready/shared`, ...
        headers["X-GPM-Route"] = route
    if affinity is not None:
        # Whether the session's own host answered (D244): `kept`, `moved` from it, or `new`.
        headers["X-GPM-Affinity"] = affinity
    if cost is not None:
        # What a hosted answer cost the app's budget — or, ahead of a stream, the most it may (D165).
        name, value = cost.split("=", 1)
        headers[name] = value
    return headers


def _delivery_for(state: RouterState, host_kind: str, request: Request) -> str:
    """Stream as the engine generates, or hold the response until it is whole? (D62)

    By host kind, because it is the kind that says whether the host can vanish mid-generation.
    An app may ask for tokens as they come, where the operator allows it.
    """
    cfg = state.config.pool.delivery
    wanted = cfg.for_kind(host_kind)
    asked = (request.headers.get("x-gpm-delivery") or "").strip().lower()
    if asked in ("stream", "buffered") and cfg.allow_request_override:
        return asked
    return wanted


async def _wait_for_disconnect(request: Request) -> None:
    while not await request.is_disconnected():
        await asyncio.sleep(0.2)


async def _unless_gone(request: Request, work: Any, until: Optional[float] = None) -> Any:
    """`work`'s result — unless the client goes away first, when `work` is cancelled and
    `ClientGone` raised. App contract §5 rule 1: cancel on disconnect, queued *or generating*;
    a whole answer is generating until its first byte, and a buffered one until its last.

    `until` (the monotonic clock) is the run's limit (D314): passed first, `work` is cancelled the
    same way — its request to the engine ended — and `RunLimitPassed` raised."""
    task = asyncio.ensure_future(work)
    gone = asyncio.create_task(_wait_for_disconnect(request))
    timeout = None if until is None else max(0.0, until - time.monotonic())
    try:
        done, _ = await asyncio.wait({task, gone}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
    except asyncio.CancelledError:
        task.cancel()
        raise
    finally:
        gone.cancel()
    if task in done:
        return task.result()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task
    if gone in done:
        raise ClientGone()
    raise RunLimitPassed()


async def _within(chunks: AsyncIterator[bytes], until: float) -> AsyncIterator[bytes]:
    """`chunks` as they come, until the run's limit (D314): `RunLimitPassed` once it passes, the
    read waiting then cancelled — which ends the request to the engine, its connection closed. One
    timer for each read, and none at all for a request with no limit: it is not wrapped."""
    reading = chunks.__aiter__()
    while True:
        left = until - time.monotonic()
        if left <= 0:
            raise RunLimitPassed()
        timer = asyncio.timeout(left)
        try:
            async with timer:
                chunk = await reading.__anext__()
        except StopAsyncIteration:
            return
        except TimeoutError:
            if timer.expired():
                raise RunLimitPassed() from None
            raise
        yield chunk


async def _acquire(state: RouterState, request: Request, need: Need, request_id: str, deadline: float, exclude: frozenset[str]) -> Assignment:
    """Wait for a worker, but stop waiting the moment the client goes away."""
    acquire = asyncio.create_task(
        state.dispatcher.acquire(need, request_id=request_id, deadline=deadline, exclude=exclude)
    )
    disconnect = asyncio.create_task(_wait_for_disconnect(request))
    done, _ = await asyncio.wait({acquire, disconnect}, return_when=asyncio.FIRST_COMPLETED)
    if acquire in done:
        # Cancelled, never awaited: the watcher sits inside Starlette's own pre-cancelled
        # scope, which swallows the cancellation, so awaiting it here would never return.
        disconnect.cancel()
        return acquire.result()
    acquire.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await acquire
    raise ClientGone()


def _ineligible_detail(
    path: str, serving: frozenset[str], ready: frozenset[str], paths_by_engine: Mapping[str, set[str]],
) -> str:
    """Why hosts are ready and none may take this request, said as specifically as the pool
    can tell.

    The commonest case has a specific answer: the request arrived on one engine's own API and
    every ready host runs another (D93). Found live: an app on Ollama's `/api/chat` against a
    pool whose only ready host ran vLLM was told "none holds a build of this model" ninety
    times, and the operator spent ten minutes and a rented host on a message that did not say
    the path was the problem — or that the `/v1` paths would have reached every engine.
    """
    if serving and ready and not (serving & ready):
        shared = sorted(
            set.intersection(*(set(paths_by_engine.get(name, set())) for name in serving | ready))
        ) if (serving | ready) <= set(paths_by_engine) else []
        served_by = ", ".join(sorted(serving))
        running = ", ".join(sorted(ready))
        detail = f"{path} is served by {served_by}; the hosts ready now run {running}, which does not serve it"
        if shared:
            detail += f" — {', '.join(shared)} would reach every engine this pool runs"
        return detail
    return "hosts are ready but none holds a build of this model that satisfies the request"


def _not_ready_on(state: RouterState, need: Need) -> list[str]:
    """The ready machines of the operator's own that hold the request's model and cannot serve it
    yet (D277) — a host is ready while any of its models is — for `no_eligible_host` to say so."""
    return sorted(
        host.host_id for host in state.hosts
        if host.state is HostState.READY and not host.hosted and not host.kind.startswith("rented")
        and host.workload is None and (need.workload is None or need.may_borrow)
        and (not need.engines or host.engine in need.engines)
        and host.holds_unready(need.model)
    )


def _unready_reason(state: RouterState) -> str:
    """Why the shared workload has no ready host. A workload's hosts coming up is not the
    shared workload preparing."""
    if any(host.state is HostState.PREPARING and host.workload is None for host in state.hosts):
        return "preparing"
    return "hosts_unreachable"


async def follow_config_file(state: RouterState, path: Path) -> None:
    """Serve under the configuration file as it is now, not as it was when the router started.

    The supervisor applies an edit — from the console or by hand — the moment the file changes,
    and the router must follow, or the two disagree. Found live: a model added to the set was
    served by a rented host within minutes, but the router kept answering `/pool/status` with
    the set it had read at start, and the app, which checks names against that list, refused
    the model without ever asking. The file is read here, off the request path; one that does
    not load leaves the running configuration exactly as it was, as it does in the supervisor.
    """
    def stamp() -> Optional[tuple]:
        # The configuration and the key files it names: `gpm key revoke` rewrites a key file and
        # leaves the configuration alone, and a revoked key must stop working without a restart.
        try:
            own = path.stat().st_mtime_ns
        except OSError:
            return None
        keys = []
        for key_file in state.config.auth.key_files():
            try:
                keys.append(key_file.stat().st_mtime_ns)
            except OSError:
                keys.append(None)
        # A hosted API's key typed into the console (D171) is not watched here: the registry
        # compares the key each client holds with the store at every read of the table.
        return (own, tuple(keys))

    seen = stamp()
    while True:
        await asyncio.sleep(state.config.pool.host_table_poll_s)
        now = stamp()
        if now is None or now == seen:
            continue
        seen = now
        try:
            new = await asyncio.to_thread(load_config, path)
        except ConfigError as exc:
            log.error("configuration did not load; keeping the running one: %s", exc)
            continue
        except Exception:  # noqa: BLE001 — the watcher must outlive anything one reading does
            log.exception("configuration could not be read; keeping the running one")
            continue
        if new.listen != state.config.listen:
            log.warning("the listen address or TLS changed in %s; that takes a router restart", path)
        try:
            state.apply(new)
        except Exception:  # noqa: BLE001
            log.exception("configuration from %s could not be applied; it is tried again at its next change", path)
            continue
        log.info("configuration reloaded from %s", path)


#: A supervisor refreshes its lock's heartbeat at the top of every pass; one older than this is
#: taken to be gone — the lock's own `stale_after`.
SUPERVISOR_STALE_S = 60.0


def _supervisor_now(database: Database, pool: str) -> dict[str, Any]:
    """`running`, and how long ago it last said so — None where no supervisor has held this pool."""
    rows = database.query("SELECT heartbeat FROM supervisor_lock WHERE pool = ?", (pool,))
    if not rows:
        return {"running": False, "heartbeat_age_s": None}
    age = max(0.0, time.time() - float(rows[0]["heartbeat"]))
    return {"running": age < SUPERVISOR_STALE_S, "heartbeat_age_s": round(age, 1)}


def create_app(
    config: PoolConfig,
    database: Optional[Database] = None,
    db_path: Optional[str | Path] = None,
    config_path: Optional[str | Path] = None,
) -> FastAPI:
    owns_database = database is None
    database = database or open_database(config, db_path)
    state = RouterState(config, database)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Pick up whatever the supervisor has already published before taking requests.
        await state.registry.refresh()
        # What hosted APIs were paid this month, so a restart forgets nothing spent (D166).
        state.budgets.load(await asyncio.to_thread(state.log.hosted_spend_since, period_starts()[1]))
        tasks = [asyncio.create_task(state.registry.run_forever(state.config.pool.host_table_poll_s))]
        if config_path is not None:
            tasks.append(asyncio.create_task(follow_config_file(state, Path(config_path))))
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            for task in tasks:
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            await state.aclose()
            if owns_database:
                database.close()

    app = FastAPI(
        title="GPM router",
        version=CONTRACT_VERSION,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.pool = state

    def _console_origins() -> frozenset[str]:
        trying = state.config.try_models()
        return frozenset(trying.console_origins) if trying is not None else frozenset()

    # The console's "Try a model" screen asks from the operator's browser (D241).
    app.add_middleware(ConsoleOrigin, origins=_console_origins)

    @app.get("/pool/status")
    async def pool_status(request: Request) -> Response:
        who = await _who(state, request)
        if who is None:
            return _error(401, "unauthorized", detail="missing or invalid app key")
        if who.provisioner is not None:
            return _error(403, "forbidden", "provisioning_key", "a provisioning key asks for workloads; it reads no pool")
        if who.workload is not None:
            return _workload_status(who.workload)
        hosts = []
        for host in state.hosts:
            if host.workload is not None:
                continue  # a workload's hosts are its own business, not the shared view's
            entry = {
                "host_id": host.host_id,
                "kind": host.kind,
                "transport": host.transport_type,
                "priority": host.priority,
                "state": host.state.value,
                "capabilities": sorted(host.capabilities),
                "workers": {"total": host.total_workers, "busy": host.busy},
                "resident": sorted(host.resident),
                "last_error": host.last_error,
            }
            hosts.append(entry)
        return JSONResponse(
            {
                "pool": state.config.pool.name,
                "contract_version": CONTRACT_VERSION,
                "engine": state.engine.name,
                "model_set": state.config.pool.model_set,
                # What each model does, and the operator's best per operation (D345, D350).
                **_what_models_do(None, list(state.config.pool.model_set), _shared_serves_now),
                "limits": {
                    "queue_timeout_s": state.config.pool.queue_timeout_s,
                    "client_time_to_first_byte_s": state.config.pool.client_time_to_first_byte_s,
                    # How long the pool waits for each model's whole answer (D321): an SDK listens
                    # at least as long, or it gives up on an answer the pool is still waiting for.
                    "whole_answer_wait_s": state.whole_answer_waits(None, list(state.config.pool.model_set)),
                },
                # How a response reaches the app, per host kind (D62). An SDK sizes its
                # time-to-first-byte from this: a held response arrives whole, so "first byte"
                # is the end of the generation, not the start.
                "delivery": {
                    "by_kind": {
                        kind: state.config.pool.delivery.for_kind(kind)
                        for kind in ("local", "fixed-remote", "rented-interruptible", "rented-on-demand")
                    },
                    "allow_request_override": state.config.pool.delivery.allow_request_override,
                    "max_redispatch": state.config.pool.delivery.max_redispatch,
                },
                "capacity": {
                    "hosts_ready": sum(1 for h in state.hosts if h.state is HostState.READY and h.workload is None),
                    "workers_total": sum(h.total_workers for h in state.hosts if h.workload is None),
                    "workers_busy": sum(h.busy for h in state.hosts if h.workload is None),
                },
                "hosts": hosts,
                # The pool's hosted budget and what is left of it (D165): every hosted answer counts.
                "budgets": {"hosted": state.budgets.left(state.hosted_budget)},
                # Whether the supervisor is there: routing carries on without it, but nothing is
                # probed, recovered, rented or released (D163). From its lock's heartbeat.
                "supervisor": await asyncio.to_thread(_supervisor_now, database, state.config.pool.name),
            },
            headers={"X-GPM-Contract": CONTRACT_VERSION},
        )

    def _shared_serves_now(model: str) -> bool:
        """Whether a ready machine or hosted API of the shared workload's may take a request for
        the model now."""
        return any(h.workload is None and h.state is HostState.READY and h.serves(model) for h in state.hosts)

    def _what_models_do(workload: Optional[str], models: list[str], ready: Callable[[str], bool]) -> dict[str, Any]:
        """`models` and `best` for a key's view of the pool (D345, D350, D351, D362).

        `models`: each of the key's models, what its builds serve (`kinds`), what they take besides
        text (`inputs`), the languages their input is in where the catalog says (`languages`),
        whether it may be served now (`ready`) and, for a best one, what it is best for now
        (`best_for: {kind: [language or "default"]}`) — never which host holds it.
        `best`: each operation the key's best models cover, by `default` and `by_language` — each
        with what its model takes, whether it is
        ready, and its place in the operator's list (`choice` of `choices`), and no model's name: an
        app that knows only what it wants done reads this; one that sends the request finds the
        name in `models`. Of a list, the answer is its first ready model, or its first where none is
        ready: a request for it may still wake a machine or rent one, by the pool's own rules."""
        config = state.config
        described: dict[str, dict[str, Any]] = {}
        for model in models:
            kinds, inputs, languages = config.model_traits(model)
            entry: dict[str, Any] = {"kinds": sorted(kinds), "inputs": sorted(inputs), "ready": ready(model)}
            if languages is not None:
                entry["languages"] = sorted(languages)
            described[model] = entry

        def answer(chosen: list[str]) -> tuple[str, dict[str, Any]]:
            place = next((at for at, model in enumerate(chosen) if described[model]["ready"]), 0)
            model = chosen[place]
            return model, {"inputs": described[model]["inputs"], "input_languages": described[model].get("languages"),
                           "ready": described[model]["ready"], "choice": place + 1, "choices": len(chosen)}

        def by_language(kind: str, entry: dict[str, list[str]]) -> dict[str, Any]:
            said: dict[str, Any] = {"default": None, "by_language": {}}
            for language, chosen in entry.items():
                model, words = answer(chosen)
                described[model].setdefault("best_for", {}).setdefault(kind, []).append(language)
                if language == "default":
                    said["default"] = words
                else:
                    said["by_language"][language] = words
            said["by_language"] = dict(sorted(said["by_language"].items()))
            return said

        best: dict[str, Any] = {}
        for kind, by_input in sorted(config.best_for(workload, models).items()):
            best[kind] = by_language(kind, by_input[ANY_INPUT])
        return {"models": described, "best": best}

    def _workload_now(name: str) -> tuple[str, tuple[str, ...]]:
        """(state, models) as the router sees it now: `ending` from the lease's end time, whether
        or not the supervisor has noticed yet."""
        workload = state.registry.workloads.get(name)
        if workload is None:
            return "ended", ()
        workload_state = workload.state
        if workload_state in ("preparing", "serving") and workload.ends_at is not None and workload.ends_at <= time.time():
            workload_state = "ending"
        return workload_state, tuple(workload.models)

    def _hosted_alone(name: Optional[str], model: Optional[str]) -> bool:
        """Whether a workload serves this model by hosted APIs alone (D165)."""
        workload = state.registry.workloads.get(name) if name is not None else None
        return workload is not None and model is not None and workload.hosted_alone(model)

    def _route_for(host: Any, need: Need) -> str:
        """`<role>/<source>` for the host that took a request (app contract, `X-GPM-Route`): a
        workload's own machine is `steady/rented`, or `when_full/rented` where it was rented for a
        burst; a borrowed one `until_ready/shared`; a hosted API `until_ready/hosted` while the
        workload has no ready host for the model, else `when_full/hosted`. The shared workload's
        own machines are `steady/shared`, the pool's hosted burst `when_full/hosted`."""
        name = need.workload
        if name is None:
            return "when_full/hosted" if host.hosted else "steady/shared"
        if host.hosted:
            # Today's fields cover only while the workload has no ready host for the model.
            covering = not _hosted_alone(name, need.model) and not state.dispatcher.ready_for(need)
            return "until_ready/hosted" if covering else "when_full/hosted"
        if host.workload == name:
            return "when_full/rented" if host.burst else "steady/rented"
        return "until_ready/shared"

    def _ready_models(name: str) -> set[str]:
        """The workload's models one of its own ready hosts holds."""
        return {
            model for h in state.hosts if h.workload == name and h.state is HostState.READY
            for model in (*h.variants, *h.literal_variants)
        }

    async def _no_lease(need: Need) -> Optional[str]:
        """Why waiting cannot help this request until an operator acts — `503 no_lease`, which the
        SDK does not wait out — or None. Only the shared workload's: a workload's key always has
        its own lease behind it, renting or serving (D115).

        From the router's snapshot of the host and lease tables. Before saying so, the lease table
        is read once more, as the keys are for a key just handed out (`_who`), by a look begun
        after this request got here: a lease opened before it must never be answered `no_lease`.
        At most one look every `CATCH_UP_S`, off the event loop, shared by every request waiting
        for it, and only on the way to this answer. A look that fails says nothing: the request is
        answered as it was before `no_lease` was sent."""
        if need.workload is not None:
            return None
        may_use_hosted = need.hosted_after is not None
        answer = state.no_lease_for(need.model, may_use_hosted=may_use_hosted)
        if answer is None:
            return None
        if not state.a_lease_would_help(need.model):
            return answer  # no lease could change it: no fresh look at the lease table
        try:
            await state.registry.catch_up(fresh=True)
        except Exception:  # noqa: BLE001 — a database that cannot be read is no reason to give up
            log.exception("the lease table could not be read again; answering as if a lease may be open")
            return None
        return state.no_lease_for(need.model, may_use_hosted=may_use_hosted)

    def _machine_starting(need: Need) -> Optional[str]:
        """Why this request waits for a machine the pool rents for its model — `503
        machine_starting`, which the supervisor counts as asking for one (D315) — or None. Only the
        shared workload's. From the router's snapshot alone, after `_no_lease` has looked at the
        lease table."""
        if need.workload is not None:
            return None
        return state.machine_starting_for(need)

    # --- programs asking for their own workloads (D117) ---
    #
    # The router only records what was asked and reads back what the supervisor answered: the
    # two never call each other, and nothing slow runs here. Every field is checked again by the
    # supervisor; what is checked here only keeps obvious junk out of the table.

    provisioning = state.registry.provisioning_store

    async def _provisioner_of(request: Request) -> tuple[Optional[str], Optional[JSONResponse]]:
        who = await _who(state, request)
        if who is None:
            return None, _error(401, "unauthorized", detail="missing or invalid key")
        if who.provisioner is None:
            return None, _error(403, "forbidden", "not_a_provisioning_key", "these calls take a provisioning key")
        if not state.config.provisioning.enabled:
            # Nothing would answer a request: say so now, rather than leave it pending for ever.
            return None, _error(403, "forbidden", "provisioning_disabled", "this pool does not take workloads from programs")
        return who.provisioner, None

    @app.post("/pool/provisioning/requests")
    async def provisioning_request(request: Request) -> Response:
        provisioner, refused = await _provisioner_of(request)
        if refused is not None:
            return refused
        raw = await request.body()
        if len(raw) > 16_384:
            return _error(413, "too_large", "request_too_large", "a request is a few fields")
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            return _error(400, "bad_request", "not_json", "the body is JSON")
        if not isinstance(body, dict) or body.get("kind") not in ("plan", "create"):
            return _error(400, "bad_request", "bad_kind", "kind is plan or create")
        key_hash = body.get("key_hash") if body["kind"] == "create" else None
        if body["kind"] == "create" and not (isinstance(key_hash, str) and len(key_hash) == 64):
            return _error(400, "bad_request", "key_hash", "a create carries key_hash: the sha256 of the workload key, in hex")
        try:
            # A create sent again — its answer lost — is the same request, pending or not.
            existing = key_hash and await asyncio.to_thread(provisioning.of_key_hash, provisioner, key_hash)
            if existing:
                return JSONResponse({"request_id": existing, "new": False}, status_code=202,
                                    headers={"X-GPM-Contract": CONTRACT_VERSION})
            # One request at a time per key, and a few a minute: every one may cost the
            # supervisor a market search, which the whole pool waits on (D117).
            if await asyncio.to_thread(provisioning.pending_of, provisioner):
                return _error(429, "busy", "request_pending", "this key has a request waiting; ask again when it is answered")
            if await asyncio.to_thread(provisioning.asked_since, provisioner, time.time() - 60) >= REQUESTS_PER_MINUTE:
                return _error(429, "busy", "too_many_requests",
                              f"at most {REQUESTS_PER_MINUTE} requests a minute per provisioning key")
            request_id, new = await asyncio.to_thread(provisioning.ask, provisioner, body["kind"], body, key_hash)
        except HashTaken as exc:
            return _error(409, "conflict", "key_hash_taken", str(exc))
        return JSONResponse({"request_id": request_id, "new": new}, status_code=202,
                            headers={"X-GPM-Contract": CONTRACT_VERSION})

    @app.get("/pool/provisioning/requests/{request_id}")
    async def provisioning_answer(request: Request, request_id: str) -> Response:
        provisioner, refused = await _provisioner_of(request)
        if refused is not None:
            return refused
        asked = await asyncio.to_thread(provisioning.get_request, request_id)
        if asked is None or asked.provisioner != provisioner:
            return _error(404, "not_found", "no_such_request", "no request of this key by that id")
        return JSONResponse(asked.view(), headers={"X-GPM-Contract": CONTRACT_VERSION})

    @app.get("/pool/provisioning/workloads/{name}")
    async def provisioning_workload(request: Request, name: str) -> Response:
        provisioner, refused = await _provisioner_of(request)
        if refused is not None:
            return refused
        workload = state.registry.workloads.get(name)
        if workload is None or workload.provisioner != provisioner:
            return _error(404, "not_found", "no_such_workload", "no workload of this key by that name")
        workload_state, models = _workload_now(name)
        mine = [h for h in state.hosts if h.workload == name]
        return JSONResponse({
            "workload": name, "state": workload_state, "model": workload.model, "models": list(models),
            "ends_at": workload.ends_at,
            "hosts_ready": sum(1 for h in mine if h.state is HostState.READY), "hosts": len(mine),
            "policy": workload.policy,
        }, headers={"X-GPM-Contract": CONTRACT_VERSION})

    @app.post("/pool/provisioning/workloads/{name}/policy")
    async def provisioning_policy(request: Request, name: str) -> Response:
        """A program changing its workload's spending policy (D165): recorded here, checked
        against its grant and answered by the supervisor, as every provisioning request is."""
        provisioner, refused = await _provisioner_of(request)
        if refused is not None:
            return refused
        workload = state.registry.workloads.get(name)
        if workload is None or workload.provisioner != provisioner:
            return _error(404, "not_found", "no_such_workload", "no workload of this key by that name")
        raw = await request.body()
        if len(raw) > 4096:
            return _error(413, "too_large", "request_too_large", "a policy is a few fields")
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            return _error(400, "bad_request", "not_json", "the body is JSON")
        if not isinstance(body, dict) or not isinstance(body.get("bursts"), dict) or "serve" in body:
            return _error(400, "bad_request", "bursts", "send bursts: {\"rented\": {...}} ({} for none)")
        if await asyncio.to_thread(provisioning.pending_of, provisioner):
            return _error(429, "busy", "request_pending", "this key has a request waiting; ask again when it is answered")
        if await asyncio.to_thread(provisioning.asked_since, provisioner, time.time() - 60) >= REQUESTS_PER_MINUTE:
            return _error(429, "busy", "too_many_requests", f"at most {REQUESTS_PER_MINUTE} requests a minute per provisioning key")
        asked = {"serve": body["serve"]} if isinstance(body.get("serve"), dict) else {"bursts": body["bursts"]}
        request_id, _ = await asyncio.to_thread(provisioning.ask, provisioner, "policy", asked, None, name)
        return JSONResponse({"request_id": request_id}, status_code=202, headers={"X-GPM-Contract": CONTRACT_VERSION})

    @app.post("/pool/provisioning/workloads/{name}/end")
    async def provisioning_end(request: Request, name: str) -> Response:
        provisioner, refused = await _provisioner_of(request)
        if refused is not None:
            return refused
        workload = state.registry.workloads.get(name)
        if workload is None or workload.provisioner != provisioner:
            return _error(404, "not_found", "no_such_workload", "no workload of this key by that name")
        # An end already waiting is the same end; otherwise the same limits as every request.
        waiting = await asyncio.to_thread(provisioning.pending_end, provisioner, name)
        if waiting is not None:
            return JSONResponse({"request_id": waiting}, status_code=202, headers={"X-GPM-Contract": CONTRACT_VERSION})
        if await asyncio.to_thread(provisioning.asked_since, provisioner, time.time() - 60) >= REQUESTS_PER_MINUTE:
            return _error(429, "busy", "too_many_requests", f"at most {REQUESTS_PER_MINUTE} requests a minute per provisioning key")
        request_id, _ = await asyncio.to_thread(provisioning.ask, provisioner, "end", {}, None, name)
        return JSONResponse({"request_id": request_id}, status_code=202, headers={"X-GPM-Contract": CONTRACT_VERSION})

    def _delivery() -> dict:
        return {
            "by_kind": {
                kind: state.config.pool.delivery.for_kind(kind)
                for kind in ("local", "fixed-remote", "rented-interruptible", "rented-on-demand")
            },
            "allow_request_override": state.config.pool.delivery.allow_request_override,
            "max_redispatch": state.config.pool.delivery.max_redispatch,
        }

    def _workload_status(name: str) -> Response:
        """One workload's view, for its own key: its hosts, its state, whether it is borrowing
        — never the rest of the pool (workloads.md §3)."""
        workload_state, models = _workload_now(name)
        mine = [h for h in state.hosts if h.workload == name]
        ready = [h for h in mine if h.state is HostState.READY]
        plan = getattr(state.registry.workloads.get(name), "plan", None) or {}
        # Per model (D118): a model borrows while none of the workload's ready hosts holds it.
        waiting_for = [m for m in models if m not in _ready_models(name) and not _hosted_alone(name, m)]
        borrowing = (
            workload_state == "preparing" and bool(waiting_for) and state.config.workloads.borrow_share > 0
            and bool(plan.get("may_borrow", True))
        )
        # A host is ready while any of its models is (D277): each model asks its own.
        own = {m for m in models if any(h.workload == name and h.state is HostState.READY and h.serves(m)
                                         for h in state.hosts)}
        lent = set(waiting_for if borrowing else []) | {m for m in models if _hosted_alone(name, m)}

        def serves_now(model: str) -> bool:
            # Its own ready machine holds it; or, while it borrows or a hosted API alone serves it,
            # a ready one of the shared workload's may take it.
            return model in own or (model in lent and _shared_serves_now(model))

        return JSONResponse(
            {
                "pool": state.config.pool.name,
                "workload": name,
                "state": workload_state,
                "contract_version": CONTRACT_VERSION,
                "model_set": list(models),
                # What each of its models does, and its best per operation (D345, D350).
                **_what_models_do(name, list(models), serves_now),
                "borrowing": borrowing,
                "borrowing_models": waiting_for if borrowing else [],
                "limits": {
                    "queue_timeout_s": state.config.pool.queue_timeout_s,
                    "client_time_to_first_byte_s": state.config.pool.client_time_to_first_byte_s,
                    "whole_answer_wait_s": state.whole_answer_waits(name, list(models)),
                },
                "delivery": _delivery(),
                "capacity": {
                    "hosts_ready": len(ready),
                    "workers_total": sum(h.total_workers for h in mine),
                    "workers_busy": sum(h.busy for h in mine),
                },
                "hosts": [
                    {"host_id": h.host_id, "kind": h.kind, "state": h.state.value,
                     "workers": {"total": h.total_workers, "busy": h.busy}}
                    for h in mine
                ],
            },
            headers={"X-GPM-Contract": CONTRACT_VERSION},
        )

    @app.get("/w/{name}/pool/status")
    async def workload_pool_status(request: Request, name: str) -> Response:
        who = await _who(state, request)
        if who is None:
            return _error(401, "unauthorized", detail="missing or invalid app key")
        if who.workload != name:
            return _error(403, "forbidden", "wrong_workload", "this key is not for that workload")
        return _workload_status(name)

    @app.get("/pool/directory")
    async def pool_directory(request: Request, q: Optional[str] = None) -> Response:
        """What this pool could serve, beyond what it serves now (D101): the model directory the
        supervisor keeps, read from the shared file. No outbound request is made here, ever —
        this process carries inference traffic — and nothing here changes the pool: `in_pool`
        says which names a request may use today.
        """
        who = await _who(state, request)
        if who is None:
            return _error(401, "unauthorized", detail="missing or invalid app key")
        if who.workload is not None or who.provisioner is not None:
            # The directory says what the shared pool could serve; a workload serves one model.
            return _error(403, "forbidden", "workload_key", "a workload key reaches its workload's model only")
        found = await asyncio.to_thread(read_directory, database, q, tuple(state.config.pool.model_set))
        return JSONResponse(found, headers={"X-GPM-Contract": CONTRACT_VERSION})

    @app.post("/{full_path:path}")
    async def inference(request: Request, full_path: str) -> Response:
        """A request on Anthropic's format is answered in it: the pool's own refusals take that
        format's error shape, so its SDK reads them, with the pool's fields beside (S12)."""
        response = await _bounded(request, full_path)
        path = _workload_prefix("/" + full_path)[1]
        if (path in anthropic_api.INFERENCE_PATHS and isinstance(response, JSONResponse)
                and response.status_code >= 400):
            try:
                content = json.loads(response.body)
            except ValueError:
                return response
            if isinstance(content, dict) and not isinstance(content.get("error"), dict):
                headers = {k: v for k, v in response.headers.items() if k.lower() not in ("content-length", "content-type")}
                return JSONResponse(anthropic_api.pool_error(response.status_code, content),
                                    status_code=response.status_code, headers=headers)
        return response

    async def _bounded(request: Request, full_path: str) -> Response:
        """Bound the body before anything reads it (D144): the caller's key first, so an
        unknown caller never makes the router hold an upload; then its size, declared and
        actual; then the router's budget for bytes held at once — counted from the moment the
        bytes start arriving, not once they all have, or a hundred uploads being read at once
        would each find the budget empty."""
        if await _who(state, request) is None:
            return _error(401, "unauthorized", detail="missing or invalid app key")
        encoding = (request.headers.get("content-encoding") or "identity").strip().lower()
        if encoding != "identity":
            return _error(400, "bad_request", "content_encoding", "send the body uncompressed, with no Content-Encoding")
        limit = int(state.config.pool.max_request_mb * 1_000_000)
        too_large = f"the body is over this pool's {state.config.pool.max_request_mb:g} MB limit"
        full = "the pool is holding as many request bytes as it allows"
        declared = (request.headers.get("content-length") or "").strip()
        if declared.isdigit() and int(declared) > limit:
            return _error(413, "request_too_large", "request_too_large", too_large)
        # Held: what this request has taken from the budget so far. Every way out before the
        # body is handed on gives it back; from then on the answer does, exactly once.
        held = 0
        handed_on = False
        try:
            if declared.isdigit():
                # The length it says it will send, taken before a byte is read: an upload that
                # will not fit is turned away now, not after it has been held.
                if not state.take_request_bytes(int(declared)):
                    return _no_capacity("uploads_full", full)
                held = int(declared)
            received = bytearray()
            async for chunk in request.stream():
                received += chunk
                if len(received) > limit:
                    return _error(413, "request_too_large", "request_too_large", too_large)
                if len(received) > held:
                    # Sent in chunks with no length said: taken as it arrives.
                    if not state.take_request_bytes(len(received) - held):
                        return _no_capacity("uploads_full", full)
                    held = len(received)
            body = bytes(received)
            del received
            # Held to what actually arrived.
            state.give_back_request_bytes(held - len(body))
            held = len(body)
            handed_on = True
        except ClientDisconnect:
            return Response(status_code=499)  # gone while sending; nobody reads the answer
        finally:
            if not handed_on:
                state.give_back_request_bytes(held)
        try:
            response = await _inference(request, full_path, body)
        except BaseException:
            state.give_back_request_bytes(held)
            raise
        if isinstance(response, StreamingResponse):
            response.body_iterator = _giving_back(response.body_iterator, held)
        else:
            state.give_back_request_bytes(held)
        return response

    async def _giving_back(chunks: AsyncIterator[bytes], size: int) -> AsyncIterator[bytes]:
        """A streamed answer holds its request's bytes until the stream ends — a resend may
        still need them until then."""
        try:
            async for chunk in chunks:
                yield chunk
        finally:
            state.give_back_request_bytes(size)

    async def _inference(request: Request, full_path: str, body: bytes) -> Response:
        named, path = _workload_prefix("/" + full_path)
        # The **path** chooses how the request is read, not the host: it has to be understood
        # before the pool knows where it will go (D93). Engines that serve the same path read it
        # identically, by construction — they share one module for it.
        engine = state.parser_for(path) or (_ANTHROPIC_READER if path in anthropic_api.INFERENCE_PATHS else None) \
            or state.engine
        request_id = uuid.uuid4().hex
        session_id = request.headers.get("x-gpm-session")
        started = time.monotonic()

        who = await _who(state, request)
        if who is None:
            return _error(401, "unauthorized", detail="missing or invalid app key")
        if who.provisioner is not None:
            return _error(403, "forbidden", "provisioning_key",
                          "a provisioning key creates workloads; it never requests a completion — use the workload's key")
        if named is not None and named != who.workload:
            # A client pointed at one workload with another's key fails loudly, rather than
            # quietly serving under whichever the key happens to reach.
            return _error(403, "forbidden", "wrong_workload", f"this key is not for workload {named!r}")
        workload_state, workload_models = (None, ())
        if who.workload is not None:
            workload_state, workload_models = _workload_now(who.workload)
            if workload_state not in ("preparing", "serving"):
                return _error(
                    503, "workload_ended", "workload_ended",
                    f"workload {who.workload!r} has ended; its key no longer reaches anything. "
                    "Ask its operator for a new workload.",
                )
        if path not in state.paths() and translate.peer(path) not in state.paths() and not _translating(state, path):
            asked = openai_api.kind_of(path)
            if asked is not None:
                # A path some engine serves, but none this pool runs (D147): what it asks for
                # cannot be had here, which says more than "no such path".
                return _error(
                    400, "bad_request", "kind_not_served",
                    f"no engine this pool runs serves {asked} ({', '.join(sorted(state.engines))}); "
                    "ask the operator for a pool that does",
                )
            served = ", ".join(sorted(state.engines))
            return _error(
                404, "not_found", "unknown_path",
                f"{path} is not an inference path of any engine this pool runs ({served})",
            )

        # Read once (D144): the model, the kind, what it carries, how it wants its answer. The
        # kind comes from the path first, so a body refused below is still logged as what it
        # asked for — a broken upload as a transcription, not as chat.
        content_type = request.headers.get("content-type", "")
        facts = RequestFacts(model=None, kind=kind_of_path(engine, path))
        refused: Optional[tuple[str, str]] = None
        try:
            if len(request.headers.getlist("content-type")) > 1:
                # Which one frames the body would be a guess, and the engine might guess the
                # other way (D144).
                raise BadUpload("the request carries more than one Content-Type header")
            if len(body) > _READ_OFF_LOOP_BYTES:
                facts = await asyncio.to_thread(facts_of, engine, path, content_type, body)
            else:
                facts = facts_of(engine, path, content_type, body)
        except AmbiguousField as ambiguous:
            refused = ("ambiguous_field", f"the body names `{ambiguous.field}` more than once or in another letter case; "
                                          "name it once, in lower case")
        except MediaNotInline as inline:
            refused = ("media_not_inline", f"{inline.what}: send pictures and sound inside the request")
        except InvalidField as invalid:
            refused = ("invalid_field", f"`{invalid.field}` is {invalid.expected}" + (
                "; the most the request may cost is held from it"))
        except BadUpload as upload:
            refused = ("bad_upload", f"the upload could not be read as one clean form: {upload.why}")
        requested = facts.model

        #: What the log keeps of this request beyond each call's own fields: the role and source of
        #: the host that last took it.
        logged: dict[str, Optional[str]] = {"route": None}

        #: Whether a host is asked for the answer whole — the app asked for no stream — said in the
        #: log of each row that names a host: the wait for a whole answer is learned from these (D321).
        whole_said: list[Optional[bool]] = [None]

        async def record(outcome: str, **fields: object) -> None:
            fields.setdefault("whole", whole_said[0] if fields.get("host_id") is not None else None)
            await state.log.record(
                RequestRecord(
                    request_id=request_id,
                    outcome=outcome,
                    session_id=session_id,
                    model_requested=requested,
                    workload=who.workload,
                    app=who.app,
                    kind=facts.kind,
                    request_bytes=len(body),
                    route=logged["route"] if fields.get("host_id") is not None else None,
                    **fields,  # type: ignore[arg-type]
                )
            )

        async def free(assignment: Assignment, *, cost: Optional[float] = 0.0) -> Optional[float]:
            """Give the worker back, and settle what was held for a hosted answer (D166): `cost`
            None charges the whole hold — the provider may have charged what it began."""
            await state.dispatcher.release(assignment)
            if assignment.hold is not None:
                return state.budgets.settle(assignment.hold, cost)
            return None

        if refused is None:
            asked = [name for name in _NOT_HONOURED if name in request.headers]
            if asked:
                refused = ("option_not_honoured", f"this pool does not honour {', '.join(asked)}; the request "
                                                  "was not sent anywhere. Send it without, or ask the operator")
        if refused is not None:
            await record("rejected", status_code=400, reason=refused[0])
            return _error(400, "bad_request", refused[0], refused[1])

        if requested is None:
            await record("rejected", status_code=400, reason="model_missing")
            return _error(400, "bad_request", "model_missing", "the request body names no model")

        if who.workload is not None:
            in_pool = requested in workload_models
            if not in_pool:
                await record("rejected", status_code=404, reason="model_not_in_workload")
                return _error(
                    404, "model_not_in_pool", "model_not_in_workload",
                    f"workload {who.workload!r} serves {', '.join(repr(m) for m in workload_models)}, not {requested!r}",
                )
        in_pool = (
            who.workload is not None  # its own model, checked above
            or requested in state.config.pool.model_set or state.dispatcher.knows_model(requested)
        )
        if not in_pool:
            await record("rejected", status_code=404, reason="model_not_in_pool")
            return _error(
                404,
                "model_not_in_pool",
                "model_not_in_pool",
                f"{requested!r} is not in this pool's model set; it will not be loaded on demand",
            )

        # Waiting cannot help a request no host this pool has or rents could ever serve (D143).
        refusal = state.refusal_for(requested, facts.kind, facts.inputs)
        if refusal is not None:
            await record("rejected", status_code=400, reason=refusal[0])
            return _error(400, "bad_request", refusal[0], refusal[1])

        # A burst its machines cannot meet may spill to a hosted API, within the pool's hosted
        # budget (D165):
        # after `after_s`, holding its worst case before it is sent (D166).
        burst = state.hosted_burst_for(who.workload)
        hosted_after: Optional[float] = None
        reserve: Any = None
        if burst is not None:
            hosted_after = started + burst.after_s
            if len(body) > _READ_OFF_LOOP_BYTES:
                asked_out = await asyncio.to_thread(_max_tokens, content_type, body)
            else:
                asked_out = _max_tokens(content_type, body)
            most_out = asked_out or burst.reserve_max_tokens
            body_size, budget = len(body), state.hosted_budget

            def reserve(host: Any, variant: Any) -> Any:
                price = state.price_of(variant.tag)
                if price is None:
                    return None
                return state.budgets.hold(budget, _worst_case(price, body_size, most_out, facts,
                                                              state.engine_of(host)))

        # Untouched wherever a host speaks the request's format; translated to one that does not
        # only where everything the request carries can be carried (S12) — or the app asked for
        # what cannot be to be dropped. Which host takes it is decided by load alone.
        lenient = (request.headers.get("x-gpm-unsupported") or "").strip().lower() == "drop"
        native = frozenset(name for name, candidate in state.engines.items() if path in candidate.inference_paths())
        translated: frozenset[str] = frozenset()
        other = translate.peer(path)
        if other is not None:
            reachable = frozenset(name for name, candidate in state.engines.items()
                                  if other in candidate.inference_paths()) - native
            if reachable:
                missing: list[str] = []
                if not lenient:
                    missing = (await asyncio.to_thread(translate.unsupported, path, body)
                               if len(body) > _READ_OFF_LOOP_BYTES else translate.unsupported(path, body))
                if not missing:
                    translated = reachable
                elif not state.reachable_through(requested, facts.kind, native):
                    await record("rejected", status_code=400, reason="unsupported_feature")
                    return _error(
                        400, "bad_request", "unsupported_feature",
                        f"{requested!r} is served here only by hosts that take this request in another format, "
                        f"and it carries what that format cannot say: {'; '.join(missing)}. Remove it, or send "
                        "`X-GPM-Unsupported: drop` to have it dropped (the answer names what was)",
                    )
        # An engine whose provider speaks its own format and serves OpenAI's paths by translating
        # them (Gemini's native API, D231): taken only where what the request carries can be carried.
        held_back: dict[str, list[str]] = {}  # each translating engine left out, with what it cannot take
        for name in _translating(state, path) - native - translated:
            candidate = state.engines[name]
            missing = [] if lenient else (await asyncio.to_thread(candidate.unsupported, path, body)
                                          if len(body) > _READ_OFF_LOOP_BYTES else candidate.unsupported(path, body))
            if not missing:
                translated = translated | {name}
                continue
            held_back[name] = missing
            if not state.reachable_through(requested, facts.kind, native | translated):
                await record("rejected", status_code=400, reason="unsupported_feature")
                return _error(
                    400, "bad_request", "unsupported_feature",
                    f"{requested!r} is served here only by hosts that take this request in another format, "
                    f"and it carries what that format cannot say: {'; '.join(missing)}. Remove it, or send "
                    "`X-GPM-Unsupported: drop` to have it dropped (the answer names what was)",
                )
        default_max = burst.reserve_max_tokens if burst is not None else translate.DEFAULT_MAX_TOKENS
        # Whether the app asked for a stream: read once, and off the loop where the body is large —
        # a picture's (D144).
        asks_stream = (await asyncio.to_thread(engine.is_streaming, path, body)
                       if len(body) > _READ_OFF_LOOP_BYTES else engine.is_streaming(path, body))
        # What is learned from (D321) is an answer that came back whole.
        whole_said[0] = not asks_stream

        # The host that last answered this session's model (D244), named by who asks: one app's
        # session is never another's, whatever the two call theirs.
        session_key = ((who.workload, who.app), affinity.named(session_id), requested)
        remembered = (state.affinity.host_for(session_key, state.config.pool.session_affinity_idle_s)
                      if state.config.pool.session_affinity and session_key[1] is not None else None)
        stayed: Optional[str] = None  # `kept`, `moved` or `new`, once a machine has taken the request
        need = Need(
            model=requested,
            hosted_after=hosted_after,
            reserve=reserve,
            wants_schema=facts.wants_schema,
            kind=facts.kind,
            inputs=facts.inputs,
            runtime_class_pin=request.headers.get("x-gpm-runtime-class"),
            prefer_host=remembered,
            # Only hosts whose engine serves this path (D93): a request on one engine's own API
            # would be a 404 on a host running the other, after the pool had called it eligible.
            engines=native | translated,
            workload=who.workload,
            # Only while the workload prepares: one that could always borrow would never need
            # sizing (D115).
            may_borrow=(workload_state == "preparing" and state.config.workloads.borrow_share > 0
                        and bool((getattr(state.registry.workloads.get(who.workload), "plan", None) or {}).get("may_borrow", True))
                        # A model served by hosted APIs alone never reaches a machine (D165).
                        and not _hosted_alone(who.workload, requested)),
            borrow_share=state.config.workloads.borrow_share,
        )
        queue_deadline = started + state.config.pool.queue_timeout_s
        # How long the model may run (D314): its workload's limit for it — the pool's file for the
        # shared one — or, on a host whose entry for the model says, the host's (D321); from when an
        # engine is sent the request until its answer has all come back. And how long the router
        # waits for an answer that comes back whole: that limit, or what is learned of the model on
        # the host (D321). Both are the host's to say, so each attempt reads them once its host is
        # chosen.
        run_limit: Optional[float] = None
        wait: Optional[whole_answer.Wait] = None
        run_until: Optional[float] = None

        def past_its_limit(host_id: str) -> Response:
            whose = (f"host {host_id!r} sets for it (hosts[].models[].max_run_s)"
                     if wait is not None and wait.source == whole_answer.SET_ON_HOST
                     else f"workload {who.workload!r} sets" if who.workload is not None
                     else "the pool sets for its shared workload (pool.max_run_s)")
            return _error(
                504, "run_limit_exceeded", "run_limit_exceeded",
                f"{requested!r} ran past {run_limit:g} s, the longest one run of it may take as {whose}; "
                "its engine was stopped and it was not run again",
            )

        excluded: set[str] = set()
        assignment: Optional[Assignment] = None
        upstream: Optional[httpx.Response] = None
        wait_s = 0.0
        dispatched_at = started
        delivery = "stream"
        raw: Optional[AsyncIterator[bytes]] = None
        buffered: list[bytes] = []
        attempts = 0
        redispatched = 0
        #: What a hosted API last said when it would not take the request, and what it meant (D229);
        #: cleared when a later failure is the more recent cause. The answer of one that had no quota
        #: for the model, returned as it came where no other host can serve it.
        provider_said: Optional[dict[str, Any]] = None
        said_meaning: Optional[str] = None
        no_quota_answer: Optional[tuple[int, bytes, Any]] = None
        max_buffer_bytes = int(state.config.pool.delivery.max_buffer_mb * 1_000_000)

        while True:
            try:
                assignment = await _acquire(state, request, need, request_id, queue_deadline, frozenset(excluded))
                # The wait is the time to a worker, measured here — not after the engine has
                # answered, which for a non-streaming call includes the whole generation.
                wait_s = time.monotonic() - started
                stayed = None  # this attempt's own: a hosted API that takes a retry says nothing of it
                if state.config.pool.session_affinity and session_key[1] is not None and not assignment.host.hosted:
                    # Remembered as the session's host from now (D244), and said in the answer.
                    stayed = ("kept" if remembered == assignment.host.host_id else "moved" if remembered else "new")
                    state.affinity.served(session_key, assignment.host.host_id, state.config.pool.session_affinity_idle_s)
            except ClientGone:
                await record("cancelled", reason="client_disconnected", queue_wait_ms=(time.monotonic() - started) * 1000)
                return Response(status_code=499)
            except NoReadyHost:
                broke = _out_of_money_for(state, need)
                if broke is not None:
                    # A workload served by hosted APIs alone, every one of them out of money (D230).
                    await record("rejected", status_code=503, reason="provider_out_of_funds", host_id=broke["host"])
                    return _no_capacity("no_eligible_host", broke.pop("detail"), broke)
                if who.workload is not None:
                    await record("rejected", status_code=503, reason="workload_preparing")
                    return _no_capacity(
                        "workload_preparing",
                        f"workload {who.workload!r} has no host ready yet"
                        + ("" if need.may_borrow else ", and it may not borrow the shared hosts"),
                    )
                no_lease = await _no_lease(need)
                if no_lease is not None:
                    await record("rejected", status_code=503, reason="no_lease")
                    return _no_capacity("no_lease", no_lease)
                starting = _machine_starting(need)
                if starting is not None:
                    await record("rejected", status_code=503, reason="machine_starting")
                    return _no_capacity("machine_starting", starting)
                reason = _unready_reason(state)
                await record("rejected", status_code=503, reason=reason)
                return _no_capacity(reason, "no host is ready to serve this request")
            except NoEligibleHost:
                if need.inputs and state.refused_for_inputs_alone(need, frozenset(excluded)):
                    await record("rejected", status_code=400, reason="input_not_accepted")
                    return _error(
                        400, "bad_request", "input_not_accepted",
                        f"no host that holds {requested!r} takes {carried_words(need.inputs)}, by the catalog or by "
                        "what its engine reports, and none the pool could add would",
                    )
                no_lease = await _no_lease(need)
                if no_lease is not None:
                    await record("rejected", status_code=503, reason="no_lease")
                    return _no_capacity("no_lease", no_lease)
                if no_quota_answer is not None and said_meaning == "no_quota":
                    # No other host could serve it: the provider's own answer, as it said it.
                    status, said_body, said_upstream = no_quota_answer
                    await record("failed", status_code=status, reason="provider_no_quota", host_id=provider_said["host"])
                    return Response(content=said_body, status_code=status,
                                    headers={k: v for k, v in said_upstream.headers.items()
                                             if k.lower() not in _DROP_DOWNSTREAM and k.lower() != "retry-after"})
                broke = None if provider_said is not None else _out_of_money_for(state, need)
                if broke is not None:
                    # Every hosted API that could serve it is out of money: said, with its words,
                    # rather than "no host holds it" (D229's follow-up).
                    await record("rejected", status_code=503, reason="provider_out_of_funds", host_id=broke["host"])
                    return _no_capacity("no_eligible_host", broke.pop("detail"), broke)
                if provider_said is not None:
                    await record("rejected", status_code=503, reason=f"provider_{said_meaning}",
                                 host_id=provider_said["host"])
                    return _no_capacity(
                        "no_eligible_host",
                        f"no other host could take it after the hosted API {provider_said['host']!r} answered "
                        f"{provider_said['status']}: {provider_said['message']}", provider_said)
                starting = _machine_starting(need)
                if starting is not None:
                    # Only a machine the pool rents could serve it, and none is ready: the shared
                    # lease rents one for it, counting this refusal as the asking (D315).
                    await record("rejected", status_code=503, reason="machine_starting")
                    return _no_capacity("machine_starting", starting)
                await record("rejected", status_code=503, reason="no_eligible_host")
                # Only where nothing else explains it: a host this request already failed on may be
                # the one that would serve it.
                coming = [] if excluded else _not_ready_on(state, need)
                return _no_capacity(
                    "no_eligible_host",
                    f"{need.model!r} is not ready yet on {', '.join(coming)}, which serve their other models "
                    "meanwhile: its build is still being fetched or loaded there, or failed — the host's status "
                    "in the console says which" if coming else
                    _ineligible_detail(
                        path,
                        need.engines,
                        frozenset(host.engine for host in state.hosts if host.state is HostState.READY),
                        {name: candidate.inference_paths() for name, candidate in state.engines.items()},
                    ),
                )
            except BudgetSpent:
                await record("rejected", status_code=503, reason="hosted_budget_spent",
                             queue_wait_ms=(time.monotonic() - started) * 1000)
                return _no_capacity(
                    "hosted_budget_spent",
                    f"only a hosted API serves {requested!r} now, and the pool's hosted budget has no room left for the request",
                )
            except QueueTimeout:
                if provider_said is not None:
                    # A hosted API refused it and nothing else took the request: the app is told what
                    # the provider said, not only that the pool waited.
                    await record("rejected", status_code=503, reason=f"provider_{said_meaning}",
                                 host_id=provider_said["host"], queue_wait_ms=(time.monotonic() - started) * 1000)
                    return _no_capacity(
                        "queue_timeout",
                        f"no worker was free past the queue limit; the hosted API {provider_said['host']!r} last "
                        f"answered {provider_said['status']}: {provider_said['message']}", provider_said)
                await record("rejected", status_code=503, reason="queue_timeout", queue_wait_ms=(time.monotonic() - started) * 1000)
                return _no_capacity("queue_timeout", "every eligible worker stayed busy past the queue limit")

            assignment.host.last_request_at = time.time()
            logged["route"] = _route_for(assignment.host, need)
            concurrency = assignment.concurrency
            model_concurrency = assignment.model_concurrency
            host_engine = state.engine_of(assignment.host)
            translation = None
            send_path, send_body, send_type = path, body, content_type
            if path not in host_engine.inference_paths():
                # A host that does not speak the request's format: translated on the way in, and
                # its answer on the way out (S12). Checked before the host was chosen.
                own = getattr(host_engine, "translation", None)
                translation = (own(path, assignment.variant.tag, lenient=lenient, default_max_tokens=default_max,
                                   stream=asks_stream)
                               if own is not None else translate.Translation(path, lenient=lenient,
                                                                             default_max_tokens=default_max))
                source = body
                if own is not None and state.thinking_of(assignment.variant.tag) == "off":
                    # The build's default, said in the app's format where the app said nothing
                    # (D187): the engine's translation carries it (D232).
                    source = with_thinking("openai-api", path, body, "off")
                try:
                    # A request with pictures in it may be tens of megabytes: off the loop (D144).
                    send_body = (await asyncio.to_thread(translation.request, source)
                                 if len(source) > _READ_OFF_LOOP_BYTES
                                 else translation.request(source))
                except (translate.Unsupported, ValueError, TypeError, AttributeError) as exc:
                    await free(assignment, cost=0.0)
                    await record("rejected", status_code=400, reason="unsupported_feature")
                    return _error(400, "bad_request", "unsupported_feature",
                                  f"the request could not be carried to the other API format: {exc}")
                send_path, send_type = translation.target_path, "application/json"
            thinking = state.thinking_of(assignment.variant.tag)
            if thinking is not None and translation is not None and says_thinking(path, body):
                thinking = None  # the app said, in the format it sent; a dropped field still counts
            rewrite = (host_engine, send_path, send_type, send_body, assignment.variant.tag, thinking)
            if len(send_body) > _READ_OFF_LOOP_BYTES:
                forwarded_type, forwarded = await asyncio.to_thread(_prepared, *rewrite)
            else:
                forwarded_type, forwarded = _prepared(*rewrite)
            hosted = assignment.host.hosted
            app_asked_usage = True
            upstream_path = send_path
            if hosted:
                # The provider's path under its own base URL; a stream asked for its usage, which
                # the budget is settled from (D164, D166).
                upstream_path = host_engine.upstream_path(send_path, _provider_paths(state, assignment.host))
                if host_engine.is_streaming(send_path, forwarded):
                    forwarded, app_asked_usage = host_engine.ask_for_usage(forwarded_type or send_type, forwarded)
                if translation is not None:
                    app_asked_usage = True  # the translation reads the usage, and says it in the app's format
                prepare = getattr(host_engine, "prepare", None)
                if prepare is not None:
                    # The prompt cache asked for, where the provider caches only when asked (S12).
                    forwarded = prepare(send_path, forwarded, state.registry.host_config(assignment.host.host_id))
            headers = _upstream_headers(request)
            if translation is not None:
                # Headers of the app's format mean nothing to a host of the other.
                headers = {k: v for k, v in headers.items() if not k.lower().startswith("anthropic-")}
            add_headers = getattr(host_engine, "request_headers", None)
            if add_headers is not None:
                headers = add_headers(headers)
            if forwarded_type:
                headers["content-type"] = forwarded_type
            run_limit, wait = state.limits_on(who.workload, requested, assignment.host, assignment.variant.tag)
            if not hosted:
                # The build chosen, named for the machine's router in front of several engine
                # processes, so it routes an upload without reading it (D144). An app's own
                # X-GPM-* headers never reach a host, so this one is always the pool's — and it
                # never goes to a provider.
                headers["x-gpm-model"] = assignment.variant.tag
                # How long it may run there: the router's own end, by the rule its wait is read by,
                # and a little more (D324). An engine with a deadline of its own takes this in its
                # place, so a run the pool waits for as long as its model on this host needs is not
                # ended sooner there. The pool's, as the one above — never a provider's.
                headers[run_limits.RUN_LIMIT_HEADER] = _engine_run_limit(run_limit, wait, asks_stream)
            timeout: Any = httpx.USE_CLIENT_DEFAULT
            if not asks_stream:
                # An answer that comes back whole sends nothing until it is done: the read waits as
                # long as its wait on this host (D321). A limit set is the run's own end — a little
                # past it here, so the limit's own answer is the one given (D314). A stream keeps the
                # client's read time: the longest it may stay silent, never a total.
                held_to = assignment.host.client.timeout
                timeout = httpx.Timeout(
                    connect=held_to.connect, write=held_to.write, pool=held_to.pool,
                    read=run_limit + _PAST_THE_RUN_LIMIT_S if run_limit is not None else wait.seconds)
            upstream_request = assignment.host.client.build_request("POST", upstream_path, content=forwarded,
                                                                    headers=headers, timeout=timeout)
            # Latency runs from the moment the engine is asked. For a non-streaming call the
            # headers arrive only after the whole generation, so measuring from after `send`
            # would report a 46-second answer as under a millisecond (seen live).
            dispatched_at = time.monotonic()
            # Each run is measured from when its engine is sent it: one run again elsewhere, its
            # first host lost before any of it reached the app, has its own (D314).
            run_until = None if run_limit is None else dispatched_at + run_limit
            attempts += 1
            try:
                upstream = await _unless_gone(request, assignment.host.client.send(upstream_request, stream=True),
                                              run_until)
            except ClientGone:
                # Gone while the engine worked on a whole answer: closing the upstream request
                # stops the generation, and the worker is free now rather than when it ends.
                with anyio.CancelScope(shield=True):
                    await free(assignment, cost=None)
                    await record("cancelled", reason="client_disconnected", host_id=assignment.host.host_id,
                                 queue_wait_ms=wait_s * 1000)
                return Response(status_code=499)
            except RunLimitPassed:
                # Past its model's limit before its answer began (D314): ended as a caller that goes
                # ends it — the engine sees its connection close and stops within its step (D312) —
                # answered, and not run again elsewhere: it would take as long again.
                with anyio.CancelScope(shield=True):
                    await free(assignment, cost=None)
                    await record("failed", status_code=504, reason="run_limit_exceeded",
                                 host_id=assignment.host.host_id, model_served=assignment.variant.tag,
                                 runtime_class=assignment.variant.runtime_class, queue_wait_ms=wait_s * 1000,
                                 latency_ms=(time.monotonic() - dispatched_at) * 1000)
                return past_its_limit(assignment.host.host_id)
            except httpx.ReadTimeout:
                # The whole request was sent and the engine was still working when the read time
                # ran out — long work, not a dead host (D144). Running it again elsewhere would
                # take as long again, so it is answered, not re-run, and not counted as a failure.
                # Which wait ran out is said: a whole answer's, and where it came from (D321), or
                # the silence a stream's first byte may take.
                host_id = assignment.host.host_id
                if asks_stream:
                    said = (f"the engine sent nothing for {state.config.pool.upstream_read_timeout_s:g} s, the longest "
                            "it may stay silent (pool.upstream_read_timeout_s)")
                else:
                    said = (f"{assignment.variant.tag!r} on {host_id!r} did not answer within {timeout.read:g} s, "
                            f"the wait for its whole answer there — {wait.words(requested, host_id, who.workload)}")
                with anyio.CancelScope(shield=True):
                    await free(assignment, cost=None)
                    await record("failed", status_code=504, reason="generation_timeout", host_id=host_id,
                                 model_served=assignment.variant.tag, queue_wait_ms=wait_s * 1000,
                                 latency_ms=(time.monotonic() - dispatched_at) * 1000,
                                 detail=None if asks_stream else wait.short())
                return _error(
                    504, "generation_timeout", "generation_timeout",
                    f"{said}; it was not run again — split long work into shorter requests",
                )
            except httpx.HTTPError as exc:
                # Failed before the first response byte: retry once, on the next eligible host
                # in priority order. Never for "no capacity" (docs/spec/app-contract.md §5).
                host_id = assignment.host.host_id
                assignment.host.failures += 1
                await free(assignment, cost=0.0)
                provider_said = said_meaning = no_quota_answer = None  # the more recent cause
                log.warning("host %s failed before first byte: %s", host_id, exc)
                excluded.add(host_id)
                state.affinity.forget(session_key, host_id)  # it failed this session: its host no longer (D244)
                if len(excluded) > 1:
                    await record("failed", status_code=503, reason="hosts_unreachable", host_id=host_id)
                    return _no_capacity("hosts_unreachable", f"two hosts failed before answering: {exc}")
                continue

            if hosted and upstream.status_code >= 400:
                # What the provider's refusal means (D164): busy — another host, after its
                # `retry-after`; out of money — never this host again in this router, never
                # retried as busy; otherwise the request's own, returned as the provider said it.
                said = await upstream.aread()
                await upstream.aclose()
                meaning = host_engine.refusal(upstream.status_code, said)
                if meaning == "no_quota":
                    # This key may never use this model as it stands (D229): not worth waiting for,
                    # and not the host's end — tried elsewhere, and the provider's own answer is the
                    # app's where nothing else can serve it.
                    host = assignment.host
                    provider_said = {"host": host.host_id, "status": upstream.status_code,
                                     "message": provider_words(said)}
                    said_meaning = meaning
                    no_quota_answer = (upstream.status_code, said, upstream)
                    await free(assignment, cost=0.0)
                    excluded.add(host.host_id)
                    state.affinity.forget(session_key, host.host_id)  # it failed this session: its host no longer (D244)
                    await record("redispatched", host_id=host.host_id, model_served=assignment.variant.tag,
                                 status_code=upstream.status_code, reason="provider_no_quota",
                                 queue_wait_ms=wait_s * 1000, cost_usd=0.0)
                    continue
                if meaning in ("busy", "out_of_funds"):
                    host = assignment.host
                    provider_said = {"host": host.host_id, "status": upstream.status_code,
                                     "message": provider_words(said)}
                    said_meaning = meaning
                    if meaning == "busy":
                        host.cooling_until = time.monotonic() + _retry_after(upstream.headers)
                    else:
                        host.out_of_funds = said[:300].decode("utf-8", "replace")
                        host.out_of_funds_at = time.time()
                        log.warning("hosted API %s is out of money: %s", host.host_id, host.out_of_funds)
                    await free(assignment, cost=0.0)
                    if meaning == "out_of_funds":
                        excluded.add(host.host_id)
                        state.affinity.forget(session_key, host.host_id)  # it failed this session: its host no longer (D244)
                    await record("redispatched", host_id=host.host_id, model_served=assignment.variant.tag,
                                 status_code=upstream.status_code, reason=f"provider_{meaning}",
                                 queue_wait_ms=wait_s * 1000, cost_usd=0.0)
                    continue
                await free(assignment, cost=0.0)
                await record("failed", host_id=assignment.host.host_id, model_served=assignment.variant.tag,
                             status_code=upstream.status_code, reason="provider_refused",
                             queue_wait_ms=wait_s * 1000, latency_ms=(time.monotonic() - dispatched_at) * 1000,
                             cost_usd=0.0)
                return Response(content=translation.error(said) if translation is not None else said,
                                status_code=upstream.status_code,
                                headers=_downstream_headers(upstream, assignment, wait_s, "stream", attempts,
                                                            translation=translation, route=logged["route"], affinity=stayed))

            delivery = _delivery_for(state, assignment.host.kind, request)
            if hosted:
                # A whole answer is held, so its cost is said with it; a stream goes as it comes,
                # its cost settled when it ends (D165).
                delivery = "stream" if asks_stream else "buffered"
            if delivery != "buffered" or upstream.status_code >= 400:
                # Streamed as the engine generates it, which is also how an error answer goes
                # back: there is nothing to gain by holding a 4xx the engine already decided.
                delivery = "stream"
                break

            # Held until whole (D62). Until the first byte reaches the client, a host lost
            # mid-generation costs a re-run rather than a broken stream.
            buffered = []
            raw = upstream.aiter_raw()

            most_held = max_buffer_bytes

            async def fill(raw: Any = raw, buffered: list = buffered, most_held: int = most_held) -> bool:
                """Hold the answer until whole; True where it outgrew the pool's limit."""
                size = 0
                async for chunk in raw:
                    buffered.append(chunk)
                    size += len(chunk)
                    if size > most_held:
                        # Bigger than the pool will hold: stream the rest rather than fail it.
                        return True
                return False

            try:
                overflowed = await _unless_gone(request, fill(), run_until)
            except (asyncio.CancelledError, ClientGone) as gone:
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()
                    await free(assignment, cost=None)
                    await record("cancelled", reason="client_disconnected", host_id=assignment.host.host_id,
                                 queue_wait_ms=wait_s * 1000)
                if isinstance(gone, ClientGone):
                    return Response(status_code=499)
                raise
            except RunLimitPassed:
                # Past its limit while held (D314): nothing has reached the app, so it is answered
                # whole — and not run again, as a host lost here would be: it would take as long again.
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()
                    await free(assignment, cost=None)
                    await record("failed", status_code=504, reason="run_limit_exceeded",
                                 host_id=assignment.host.host_id, model_served=assignment.variant.tag,
                                 runtime_class=assignment.variant.runtime_class, queue_wait_ms=wait_s * 1000,
                                 latency_ms=(time.monotonic() - dispatched_at) * 1000)
                return past_its_limit(assignment.host.host_id)
            except Exception as exc:  # noqa: BLE001 — every upstream failure means the same here
                host_id = assignment.host.host_id
                assignment.host.failures += 1
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()
                    await free(assignment, cost=None)
                log.warning("host %s failed while buffering: %s", host_id, exc)
                provider_said = said_meaning = no_quota_answer = None  # the more recent cause
                excluded.add(host_id)
                state.affinity.forget(session_key, host_id)  # it failed this session: its host no longer (D244)
                await record(
                    "redispatched", host_id=host_id, worker_id=assignment.worker.worker_id,
                    model_served=assignment.variant.tag, runtime_class=assignment.variant.runtime_class,
                    queue_wait_ms=wait_s * 1000, latency_ms=(time.monotonic() - dispatched_at) * 1000,
                    reason="upstream_lost_while_buffering",
                )
                if redispatched >= state.config.pool.delivery.max_redispatch:
                    await record("failed", status_code=503, reason="host_lost", host_id=host_id)
                    return _no_capacity(
                        "host_lost",
                        "the host serving this request was lost before any of it reached you; "
                        "nothing partial was sent",
                    )
                redispatched += 1
                # The client has received nothing, so the pool runs it again itself.
                queue_deadline = time.monotonic() + state.config.pool.queue_timeout_s
                continue

            if overflowed:
                delivery = "stream-after-overflow"
            break

        assert assignment is not None and upstream is not None
        held = assignment
        prefix = b"".join(buffered)
        rest = raw if prefix else upstream.aiter_raw()
        if run_until is not None:
            # A stream runs to its limit too (D314): cut there, its engine's request ended.
            rest = _within(rest, run_until)

        if delivery == "buffered":
            # Whole, and byte-identical to what the engine sent: the frames are the engine's
            # own, in order, so a client that asked for a stream still parses a stream.
            held.host.requests_served += 1
            cost_header: Optional[str] = None
            charged: dict[str, Any] = {}
            with anyio.CancelScope(shield=True):
                await upstream.aclose()
                # Counted from what the host sent, before any translation back (S12).
                reader, read_path = (host_engine, send_path) if translation is not None else (engine, path)
                tokens_out, generate_ms = reader.usage(read_path, prefix[-_USAGE_TAIL_BYTES:])
                if held.hold is not None:
                    # A large answer is read in a worker thread (D144).
                    charged = (await asyncio.to_thread(_charge, state, held, prefix, send_path, facts)
                               if len(prefix) > _READ_OFF_LOOP_BYTES else _charge(state, held, prefix, send_path, facts))
                    cost_header = f"X-GPM-Cost-USD={charged['cost_usd']:.6f}"
                await free(held, cost=charged.get("cost_usd") if held.hold is not None else 0.0)
                await record(
                    "ok",
                    host_id=held.host.host_id,
                    worker_id=held.worker.worker_id,
                    model_served=held.variant.tag,
                    runtime_class=held.variant.runtime_class,
                    queue_wait_ms=wait_s * 1000,
                    latency_ms=(time.monotonic() - dispatched_at) * 1000,
                    status_code=upstream.status_code,
                    tokens_out=tokens_out,
                    generate_ms=generate_ms,
                    borrowed=held.borrowed,
                    concurrency=concurrency,
                    model_concurrency=model_concurrency,
                    **charged,
                )
            content = prefix
            if translation is not None:
                try:
                    content = translation.response(prefix) if upstream.status_code < 400 else translation.error(prefix)
                except (ValueError, TypeError, AttributeError):
                    # A build's answer the translation could not read: said, not passed on raw.
                    return _error(502, "bad_gateway", "untranslatable_answer",
                                  "the host's answer could not be carried back to the format asked in")
            headers = _downstream_headers(upstream, assignment, wait_s, delivery, attempts, cost_header,
                                          translation=translation, route=logged["route"], affinity=stayed)
            if content is not prefix:
                headers.pop("content-length", None)
                headers.pop("Content-Length", None)
            return Response(content=content, status_code=upstream.status_code, headers=headers)

        strip = _UsageFrameFilter(state.engine_of(held.host).is_usage_frame) if (
            held.host.hosted and not app_asked_usage) else None

        # A translated stream is rewritten frame by frame as it comes; a translated whole answer
        # (one that outgrew the buffer, or an error) is translated once it is whole (S12).
        rewriter = translation.stream() if (translation is not None and upstream.status_code < 400
                                            and asks_stream) else None
        whole: Optional[bytearray] = bytearray() if (translation is not None and rewriter is None) else None
        # An engine's refusal, read for the request log's code and figures (D261): a few kilobytes.
        refusal_body: Optional[bytearray] = bytearray() if upstream.status_code >= 400 else None

        async def stream() -> AsyncIterator[bytes]:
            outcome = "ok"
            # The counts live in the final frame, so a few kilobytes of tail is all it takes —
            # and nothing of what was generated is kept beyond the moment it is read (D67). The
            # head too: a stream of Anthropic's format says its input counts first.
            tail = bytearray()
            head = bytearray()
            try:
                for chunk in ([prefix] if prefix else []):
                    # What was buffered before the response outgrew the pool's limit; the rest
                    # continues from the same iterator, never a second pass over the stream.
                    head.extend(chunk[:_USAGE_TAIL_BYTES])
                    tail.extend(chunk)
                    del tail[:-_USAGE_TAIL_BYTES]
                    if refusal_body is not None:
                        refusal_body.extend(chunk[:_REFUSAL_BYTES + 1 - len(refusal_body)])
                    if whole is not None:
                        whole.extend(chunk)
                    elif rewriter is not None:
                        yield rewriter.feed(chunk)
                    else:
                        yield chunk
                async for chunk in rest:
                    if len(head) < _USAGE_TAIL_BYTES:
                        head.extend(chunk[:_USAGE_TAIL_BYTES - len(head)])
                    tail.extend(chunk)
                    del tail[:-_USAGE_TAIL_BYTES]
                    if refusal_body is not None and len(refusal_body) <= _REFUSAL_BYTES:
                        refusal_body.extend(chunk[:_REFUSAL_BYTES + 1 - len(refusal_body)])
                    if whole is not None:
                        whole.extend(chunk)
                    elif rewriter is not None:
                        rewritten = rewriter.feed(chunk)
                        if rewritten:
                            yield rewritten
                    elif strip is None:
                        yield chunk
                    else:
                        # The usage chunk the pool asked a provider for, removed where the app
                        # did not ask for it itself (D166); every other frame passes as it was.
                        passed = strip.feed(chunk)
                        if passed:
                            yield passed
                if strip is not None:
                    left = strip.flush()
                    if left:
                        yield left
                if rewriter is not None:
                    left = rewriter.finish_stream()
                    if left:
                        yield left
                    if getattr(rewriter, "errored", False):
                        outcome = "stream_error"  # the provider's error, passed on (D232)
                if whole is not None and translation is not None:
                    yield (translation.response(bytes(whole)) if upstream.status_code < 400
                           else translation.error(bytes(whole)))
            except asyncio.CancelledError:
                outcome = "cancelled"
                raise
            except RunLimitPassed:
                # Past its model's limit mid-stream (D314): the app's connection is closed before the
                # stream's own end — as a host lost mid-stream leaves it — and the engine's request
                # ended below. Not the host's failure.
                outcome = "run_limit"
                raise
            except Exception:
                outcome = "stream_error"
                raise
            finally:
                if outcome == "ok":
                    held.host.requests_served += 1
                elif outcome != "run_limit":
                    held.host.failures += 1
                # The client may already be gone; closing the upstream request frees the
                # worker and stops work nobody is listening to.
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()
                    # Head and tail may overlap on a short answer; counts read each field once.
                    counted = bytes(head) + b"\n\n" + bytes(tail)
                    final = getattr(rewriter, "final_tail", None)
                    if final is not None:
                        # A translation that read the stream's events whole says its last count
                        # itself (D231): a final frame larger than the tail is never misread.
                        counted = final()
                    reader, read_path = (host_engine, send_path) if translation is not None else (engine, path)
                    tokens_out, generate_ms = reader.usage(read_path, counted)
                    charged: dict[str, Any] = {}
                    if held.hold is not None:
                        # A stream cut before its usage came is charged what was held for it.
                        charged = _charge(state, held, counted, send_path, facts)
                    await free(held, cost=charged.get("cost_usd") if held.hold is not None else 0.0)
                    said = engine_refusal(upstream.status_code, bytes(refusal_body)) if refusal_body is not None else {}
                    if outcome == "run_limit":
                        said = {"reason": "run_limit_exceeded"}
                    await record(
                        "failed" if outcome == "run_limit" else outcome,
                        host_id=held.host.host_id,
                        worker_id=held.worker.worker_id,
                        model_served=held.variant.tag,
                        runtime_class=held.variant.runtime_class,
                        queue_wait_ms=wait_s * 1000,
                        latency_ms=(time.monotonic() - dispatched_at) * 1000,
                        status_code=upstream.status_code,
                        tokens_out=tokens_out,
                        generate_ms=generate_ms,
                        borrowed=held.borrowed,
                        concurrency=concurrency,
                        model_concurrency=model_concurrency,
                        **charged,
                        **said,
                    )

        # Ahead of a stream only the most it may cost can be said; what it cost is in the request
        # log and the budget once it ends (D165).
        most = f"X-GPM-Cost-Max-USD={held.hold.amount:.6f}" if held.hold is not None else None
        passed_on = _downstream_headers(upstream, assignment, wait_s, delivery, attempts, most,
                                        translation=translation, route=logged["route"], affinity=stayed)
        return StreamingResponse(stream(), status_code=upstream.status_code, headers=passed_on)

    return app
