"""Between OpenAI's format and Google's Gemini API in its own format (D231).

Apps speak OpenAI's format to the pool, as they do to every host; a `gemini-api` host is sent each
request in Gemini's native format (`generateContent`, `streamGenerateContent`,
`batchEmbedContents`) and its answer is carried back — the way S12 carries OpenAI's format to
Anthropic's.

Each direction is a closed mapping, as S12's is: a field the mapping knows is carried, one that says
its default is passed over, and anything else is refused by name (`Unsupported`), or dropped where
the app asked (`X-GPM-Unsupported: drop`) and named in the answer's `X-GPM-Dropped`.

- **Chat** (`/v1/chat/completions`): messages become `contents` (the system's become
  `systemInstruction`), pictures and sound sent inline become `inlineData`, tools become
  `functionDeclarations`; the answer's text, tool calls and finish reason come back as OpenAI's,
  streamed or whole. **The answer's length is bounded by what was held for it** — `max_tokens`, or
  the pool's reserve where the app named none — since Gemini's own limit is far above it.
  **Thought signatures** (Gemini 3: required back with a function call, or Google answers 400) are
  carried as Google's own compatible layer carries them, in `extra_content.google.thought_signature`
  of a tool call or of the assistant message; a call the app built itself is sent with the value
  Google names for history it did not write. Chat answers are text.
- **Embeddings** (`/v1/embeddings`): one `batchEmbedContents`, one vector per input, in order.

Usage is read from `usageMetadata` before the answer is translated: thinking is charged as output,
as Google bills it (D223).
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Optional

from .translate import Unsupported, _dumps, _Missing

CHAT_PATH = "/v1/chat/completions"
EMBED_PATH = "/v1/embeddings"
PATHS = frozenset({CHAT_PATH, EMBED_PATH})

#: What Google names for a call in the history it did not write itself (its thought-signature guide).
SKIP_SIGNATURE = "skip_thought_signature_validator"
#: Most stop sequences Gemini takes.
MOST_STOPS = 5


def model_path(tag: str) -> str:
    """`models/<id>`, as Gemini's paths name a model; a tag listed under `models/` is used as it is."""
    return tag if tag.startswith("models/") else f"models/{tag}"


def _inline(url: str, kind: str = "image/") -> Optional[dict[str, Any]]:
    """`{mimeType, data}` from a `data:` URL of a picture; None for anything else — a link (refused
    before, D143) or another kind of file in a picture's part: Gemini bills a video by its frames and
    a document by its pages, which a hold counting bytes would not cover."""
    if not (isinstance(url, str) and url.startswith("data:") and ";base64," in url):
        return None
    mime, data = url[len("data:"):].split(";base64,", 1)
    if not mime.lower().startswith(kind):
        return None
    return {"mimeType": mime, "data": data}


def limit_of(request: dict[str, Any], default: int) -> int:
    """The most a request may generate, read as the router reads it for its hold (D166): the first
    of `max_completion_tokens` and `max_tokens` that is a positive whole number, else `default`."""
    for key in ("max_completion_tokens", "max_tokens"):
        value = request.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return default


_AUDIO_MIME = {"wav": "audio/wav", "mp3": "audio/mp3", "flac": "audio/flac", "aac": "audio/aac",
               "ogg": "audio/ogg", "aiff": "audio/aiff", "pcm16": "audio/l16"}


def _parts(content: Any, missing: _Missing, where: str) -> list[dict[str, Any]]:
    """An OpenAI message's content as Gemini parts."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"text": content}] if content else []
    parts: list[dict[str, Any]] = []
    for part in content if isinstance(content, list) else []:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in ("text", "input_text"):
            parts.append({"text": part.get("text", "")})
        elif kind in ("image_url", "input_image"):
            image = part.get("image_url")
            url = image.get("url") if isinstance(image, dict) else image
            inline = _inline(url)
            if inline is None:
                missing.add(f"{where} picture that is not one sent inside the request as an image")
            else:
                parts.append({"inlineData": inline})
        elif kind == "input_audio":
            audio = part.get("input_audio")
            mime = _AUDIO_MIME.get(str(audio.get("format", "")).lower()) if isinstance(audio, dict) else None
            if mime is None or not isinstance(audio.get("data"), str):
                missing.add(f"{where} sound format {audio.get('format') if isinstance(audio, dict) else audio!r}")
            else:
                parts.append({"inlineData": {"mimeType": mime, "data": audio["data"]}})
        else:
            missing.add(f"{where} content part {kind!r}")
    return parts


def _signature_of(holder: Any) -> Optional[str]:
    extra = holder.get("extra_content") if isinstance(holder, dict) else None
    google = extra.get("google") if isinstance(extra, dict) else None
    signature = google.get("thought_signature") if isinstance(google, dict) else None
    return signature if isinstance(signature, str) and signature else None


# ====================================================================================
# Chat
# ====================================================================================

_CHAT_CARRIED = {"model", "messages", "max_tokens", "max_completion_tokens", "temperature", "top_p", "stop",
                 "stream", "stream_options", "tools", "tool_choice", "parallel_tool_calls", "user", "metadata",
                 "seed", "presence_penalty", "frequency_penalty", "response_format", "reasoning_effort",
                 "modalities", "store"}
_CHAT_DEFAULTS = {"n": (1,), "logprobs": (False,), "top_logprobs": (0,), "service_tier": ("auto", "default")}
#: OpenAI's reasoning efforts as Gemini's thinking levels (its thinking guide); "none" as no thinking
#: budget, which every generation takes (Gemini 4 maps it to its lowest level), where the lowest
#: level is not offered by every model.
_LEVELS = {"minimal": "MINIMAL", "low": "LOW", "medium": "MEDIUM", "high": "HIGH", "xhigh": "XHIGH"}


def chat_request(body: bytes, *, lenient: bool = False, default_max_tokens: int) -> tuple[bytes, list[str]]:
    """An OpenAI chat request as a Gemini `generateContent` body, and what was dropped."""
    request = json.loads(body)
    if not isinstance(request, dict):
        raise ValueError("the body is not a JSON object")
    missing = _Missing(lenient)
    for key, value in request.items():
        if key in _CHAT_CARRIED:
            continue
        if key in _CHAT_DEFAULTS and value in (None, *_CHAT_DEFAULTS[key]):
            continue
        missing.add(key)
    system: list[dict[str, Any]] = []
    contents: list[dict[str, Any]] = []
    names: dict[str, str] = {}  # a tool call's id -> its function's name, for its answer

    def add(role: str, parts: list[dict[str, Any]]) -> None:
        if not parts:
            return
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(parts)  # one turn: Gemini's alternate
        else:
            contents.append({"role": role, "parts": list(parts)})

    for message in request.get("messages") or []:
        if not isinstance(message, dict):
            missing.add("a message that is not an object")
            continue
        role = message.get("role")
        if role in ("system", "developer"):
            parts = _parts(message.get("content"), missing, role)
            if any("text" not in p for p in parts):
                missing.add(f"{role} picture or sound (Gemini's system instruction is text)")
            system += [p for p in parts if "text" in p]
        elif role == "user":
            add("user", _parts(message.get("content"), missing, "user"))
        elif role == "assistant":
            parts = _parts(message.get("content"), missing, "assistant")
            text_signature = _signature_of(message)
            if text_signature and parts:
                parts[-1]["thoughtSignature"] = text_signature
            for i, call in enumerate(c for c in message.get("tool_calls") or [] if isinstance(c, dict)):
                function = call.get("function") if isinstance(call.get("function"), dict) else {}
                try:
                    arguments = json.loads(function.get("arguments") or "{}")
                except ValueError:
                    arguments = {}
                call_id = call.get("id") if isinstance(call.get("id"), str) else None
                part: dict[str, Any] = {"functionCall": {"name": function.get("name", ""), "args": arguments}}
                if call_id:
                    part["functionCall"]["id"] = call_id
                    names[call_id] = function.get("name", "")
                signature = _signature_of(call)
                if signature:
                    part["thoughtSignature"] = signature
                elif i == 0:
                    # A call not written by Gemini (or its signature lost): Google's value for such history.
                    part["thoughtSignature"] = SKIP_SIGNATURE
                parts.append(part)
            add("model", parts)
        elif role == "tool":
            call_id = message.get("tool_call_id") or ""
            content = message.get("content")
            given = [] if isinstance(content, str) else _parts(content, missing, "tool")
            if any("text" not in p for p in given):
                missing.add("tool result picture or sound (carried as text)")
            text = content if isinstance(content, str) else "".join(p.get("text", "") for p in given if "text" in p)
            response: dict[str, Any] = {"name": names.get(call_id, ""), "response": {"result": text}}
            if call_id:
                response["id"] = call_id
            add("user", [{"functionResponse": response}])
        else:
            missing.add(f"message role {role!r}")

    out: dict[str, Any] = {"contents": contents}
    if system:
        out["systemInstruction"] = {"parts": system}
    config: dict[str, Any] = {}
    # Bounded by what was held for it: Gemini's own most is far above any hold (D166).
    config["maxOutputTokens"] = limit_of(request, default_max_tokens)
    for key, name in (("temperature", "temperature"), ("top_p", "topP"), ("seed", "seed"),
                      ("presence_penalty", "presencePenalty"), ("frequency_penalty", "frequencyPenalty")):
        if request.get(key) is not None:
            config[name] = request[key]
    stop = request.get("stop")
    if stop:
        stops = [stop] if isinstance(stop, str) else list(stop)
        if len(stops) > MOST_STOPS:
            missing.add(f"stop (Gemini takes at most {MOST_STOPS})")
        config["stopSequences"] = stops[:MOST_STOPS]
    response_format = request.get("response_format")
    if isinstance(response_format, dict):
        kind = response_format.get("type")
        if kind == "json_object":
            config["responseMimeType"] = "application/json"
        elif kind == "json_schema":
            schema = (response_format.get("json_schema") or {}).get("schema")
            config["responseMimeType"] = "application/json"
            if isinstance(schema, dict):
                config["responseJsonSchema"] = schema
        elif kind not in (None, "text"):
            missing.add(f"response_format {kind!r}")
    effort = request.get("reasoning_effort")
    if effort is not None:
        level = _LEVELS.get(str(effort).lower())
        if str(effort).lower() == "none":
            config["thinkingConfig"] = {"thinkingBudget": 0}
        elif level is None:
            missing.add(f"reasoning_effort {effort!r}")
        else:
            config["thinkingConfig"] = {"thinkingLevel": level}
    modalities = request.get("modalities")
    if modalities not in (None, ["text"]):
        missing.add("modalities (a chat answer is text here)")
    # Text only: a model that can draw, asked through chat, would otherwise make a picture this
    # format cannot carry back, and be billed for it.
    config["responseModalities"] = ["TEXT"]
    out["generationConfig"] = config
    tools = request.get("tools")
    if tools:
        declarations = []
        for tool in tools:
            function = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(function, dict) or tool.get("type") != "function":
                missing.add(f"tool type {tool.get('type') if isinstance(tool, dict) else tool!r}")
                continue
            declaration: dict[str, Any] = {"name": function.get("name", "")}
            if function.get("description"):
                declaration["description"] = function["description"]
            if isinstance(function.get("parameters"), dict):
                declaration["parametersJsonSchema"] = function["parameters"]
            declarations.append(declaration)
        if declarations:
            out["tools"] = [{"functionDeclarations": declarations}]
    choice = request.get("tool_choice")
    if choice is not None:
        if choice == "auto":
            mode: dict[str, Any] = {"mode": "AUTO"}
        elif choice == "none":
            mode = {"mode": "NONE"}
        elif choice == "required":
            mode = {"mode": "ANY"}
        elif isinstance(choice, dict) and isinstance(choice.get("function"), dict):
            mode = {"mode": "ANY", "allowedFunctionNames": [choice["function"].get("name", "")]}
        else:
            missing.add("tool_choice")
            mode = {}
        if mode:
            out["toolConfig"] = {"functionCallingConfig": mode}
    if request.get("parallel_tool_calls") is False:
        missing.add("parallel_tool_calls (Gemini cannot be held to one call)")
    return _dumps(out), missing.done()


_FINISH = {"STOP": "stop", "MAX_TOKENS": "length", "CONTINUATION": "length"}
_FILTERED = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY",
             "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION", "LANGUAGE"}


def _finish(reason: Optional[str], has_calls: bool) -> Optional[str]:
    if reason is None:
        return None
    if has_calls:
        return "tool_calls"
    if reason in _FILTERED:
        return "content_filter"
    return _FINISH.get(reason, "stop")


def usage_of(metadata: Any) -> dict[str, Any]:
    """Gemini's `usageMetadata` in OpenAI's chat shape: thinking counted as output, as billed."""
    m = metadata if isinstance(metadata, dict) else {}
    prompt = int(m.get("promptTokenCount") or 0) + int(m.get("toolUsePromptTokenCount") or 0)
    thoughts = int(m.get("thoughtsTokenCount") or 0)
    completion = int(m.get("candidatesTokenCount") or 0) + thoughts
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
            "prompt_tokens_details": {"cached_tokens": int(m.get("cachedContentTokenCount") or 0)},
            "completion_tokens_details": {"reasoning_tokens": thoughts}}


def _answer_parts(answer: dict[str, Any]) -> tuple[list[dict[str, Any]], Optional[str]]:
    candidates = answer.get("candidates") or []
    first = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
    content = first.get("content") if isinstance(first.get("content"), dict) else {}
    parts = [p for p in content.get("parts") or [] if isinstance(p, dict) and not p.get("thought")]
    reason = first.get("finishReason")
    if not candidates and isinstance(answer.get("promptFeedback"), dict) and answer["promptFeedback"].get("blockReason"):
        reason = "SAFETY"
    return parts, reason


def _call_of(part: dict[str, Any], index: int) -> dict[str, Any]:
    call = part["functionCall"]
    out: dict[str, Any] = {"id": call.get("id") or f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                           "function": {"name": call.get("name", ""), "arguments": json.dumps(call.get("args") or {})}}
    if part.get("thoughtSignature"):
        out["extra_content"] = {"google": {"thought_signature": part["thoughtSignature"]}}
    return out


def chat_response(body: bytes, model: str) -> bytes:
    """A whole Gemini answer as an OpenAI chat completion."""
    answer = json.loads(body)
    parts, reason = _answer_parts(answer)
    text_parts = [p for p in parts if isinstance(p.get("text"), str)]
    calls = [_call_of(p, i) for i, p in enumerate(p for p in parts if isinstance(p.get("functionCall"), dict))]
    message: dict[str, Any] = {"role": "assistant",
                               "content": "".join(p["text"] for p in text_parts) or (None if calls else "")}
    if calls:
        message["tool_calls"] = calls
    signature = next((p["thoughtSignature"] for p in reversed(text_parts) if p.get("thoughtSignature")), None)
    if signature:
        message["extra_content"] = {"google": {"thought_signature": signature}}
    return _dumps({
        "id": "chatcmpl-" + str(answer.get("responseId") or uuid.uuid4().hex), "object": "chat.completion",
        "created": int(time.time()), "model": answer.get("modelVersion") or model,
        "choices": [{"index": 0, "message": message, "finish_reason": _finish(reason, bool(calls)) or "stop"}],
        "usage": usage_of(answer.get("usageMetadata")),
    })


def _sse_events(buffer: bytearray, scanned: list[int]) -> list[dict[str, Any]]:
    """Whole `data:` events taken from the front of `buffer`, parsed; what is left stays. Bytes
    already scanned for a frame's end are not scanned again (`scanned[0]`), so a large frame arriving
    in many chunks costs its size once, not its size times its chunks."""
    events = []
    while True:
        start = max(0, scanned[0] - 3)
        ends = [i for i in (buffer.find(b"\n\n", start), buffer.find(b"\r\n\r\n", start)) if i >= 0]
        if not ends:
            scanned[0] = len(buffer)
            return events
        end = min(ends)
        sep = 4 if buffer[end:end + 4] == b"\r\n\r\n" else 2
        frame = bytes(buffer[:end])
        del buffer[:end + sep]
        scanned[0] = 0
        data = b"".join(line[len(b"data:"):].strip() for line in frame.splitlines() if line.startswith(b"data:"))
        if not data or data == b"[DONE]":
            continue
        try:
            parsed = json.loads(data)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            events.append(parsed)


class ChatStream:
    """Gemini's stream of whole answers-so-far, rewritten as OpenAI's chunks as it comes."""

    def __init__(self, model: str, include_usage: bool):
        self.model = model
        self.include_usage = include_usage
        self.buffer = bytearray()
        self.scanned = [0]
        self.id = "chatcmpl-" + uuid.uuid4().hex
        self.started = False
        self.calls = 0
        self.finished: Optional[str] = None
        self.usage: Any = None
        self.signature: Optional[str] = None
        self.errored = False

    def _chunk(self, delta: dict[str, Any], finish: Optional[str] = None, usage: Any = None) -> bytes:
        chunk: dict[str, Any] = {"id": self.id, "object": "chat.completion.chunk", "created": int(time.time()),
                                 "model": self.model,
                                 "choices": [] if usage is not None else [{"index": 0, "delta": delta, "finish_reason": finish}]}
        if usage is not None:
            chunk["usage"] = usage
        return b"data: " + _dumps(chunk) + b"\n\n"

    def feed(self, chunk: bytes) -> bytes:
        self.buffer.extend(chunk)
        out = bytearray()
        for event in _sse_events(self.buffer, self.scanned):
            if isinstance(event.get("error"), dict):
                # An error in the middle of the stream: said in OpenAI's form, and the stream not
                # finished as though it had answered (D232).
                self.errored = True
                out += b"data: " + error_into(_dumps(event)) + b"\n\n"
                continue
            if isinstance(event.get("usageMetadata"), dict):
                self.usage = event["usageMetadata"]  # a running total: the last is the answer's
            if event.get("modelVersion"):
                self.model = event["modelVersion"]
            parts, reason = _answer_parts(event)
            delta: dict[str, Any] = {}
            if not self.started:
                delta["role"] = "assistant"
                self.started = True
            text = "".join(p["text"] for p in parts if isinstance(p.get("text"), str))
            if text:
                delta["content"] = text
            for p in parts:
                if p.get("thoughtSignature") and not isinstance(p.get("functionCall"), dict):
                    self.signature = p["thoughtSignature"]
            calls = []
            for p in parts:
                if isinstance(p.get("functionCall"), dict):
                    call = _call_of(p, self.calls)
                    call["index"] = self.calls
                    self.calls += 1
                    calls.append(call)
            if calls:
                delta["tool_calls"] = calls
            if delta:
                out += self._chunk(delta)
            if reason is not None:
                self.finished = _finish(reason, self.calls > 0)
        return bytes(out)

    def final_tail(self) -> bytes:
        """What the stream is charged from (D231): the last running total of a stream seen to its
        finish, from events read whole — never a tail the size of a frame cut it from. Empty where it
        never finished: the hold is charged, as for any stream cut short."""
        if self.finished is None or self.errored or not isinstance(self.usage, dict):
            return b"{}"
        return _dumps({"usageMetadata": self.usage})

    def finish_stream(self) -> bytes:
        if self.finished is None or self.errored:
            # Cut short, or ended in an error: no finish and no `[DONE]`, so an app's SDK sees a
            # stream that did not complete rather than one that did (D232). It is charged its hold.
            return b""
        out = bytearray()
        last: dict[str, Any] = {}
        if self.signature:
            last["extra_content"] = {"google": {"thought_signature": self.signature}}
        out += self._chunk(last, self.finished or "stop")
        if self.include_usage:
            out += self._chunk({}, usage=usage_of(self.usage))
        out += b"data: [DONE]\n\n"
        return bytes(out)


# ====================================================================================
# Embeddings
# ====================================================================================

_EMBED_DEFAULTS = {"encoding_format": ("float",)}


def embed_request(body: bytes, tag: str, *, lenient: bool = False) -> tuple[bytes, list[str]]:
    """An OpenAI embedding request as one Gemini `batchEmbedContents`: a vector per input."""
    request = json.loads(body)
    if not isinstance(request, dict):
        raise ValueError("the body is not a JSON object")
    missing = _Missing(lenient)
    for key, value in request.items():
        if key in ("model", "input", "dimensions", "user"):
            continue
        if key in _EMBED_DEFAULTS and value in _EMBED_DEFAULTS[key]:
            continue
        missing.add(key)
    given = request.get("input")
    inputs = given if isinstance(given, list) else [given]
    if not inputs or not all(isinstance(text, str) for text in inputs):
        raise Unsupported(["input (text only: Gemini takes no token ids here)"])
    one: dict[str, Any] = {"model": model_path(tag)}
    dimensions = request.get("dimensions")
    if isinstance(dimensions, int) and not isinstance(dimensions, bool) and dimensions > 0:
        one["outputDimensionality"] = dimensions
    requests = [{**one, "content": {"parts": [{"text": text}]}} for text in inputs]
    return _dumps({"requests": requests}), missing.done()


def embed_response(body: bytes, model: str) -> bytes:
    answer = json.loads(body)
    vectors = [e.get("values") or [] for e in answer.get("embeddings") or [] if isinstance(e, dict)]
    usage = answer.get("usageMetadata") if isinstance(answer.get("usageMetadata"), dict) else {}
    prompt = int(usage.get("promptTokenCount") or 0)
    return _dumps({"object": "list", "model": model,
                   "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)],
                   "usage": {"prompt_tokens": prompt, "total_tokens": prompt}})


# ====================================================================================
# Errors, and one request's translation as the router uses it
# ====================================================================================


def error_into(body: bytes) -> bytes:
    """Google's error answer in OpenAI's shape: its message, its status as the type."""
    try:
        parsed = json.loads(body)
    except ValueError:
        return body
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        parsed = parsed[0]
    error = parsed.get("error") if isinstance(parsed, dict) else None
    if not isinstance(error, dict):
        return body
    return _dumps({"error": {"message": error.get("message", ""), "type": error.get("status") or "api_error",
                             "code": error.get("code")}})


class Translation:
    """How one OpenAI-format request is carried to a Gemini host, and its answer back."""

    def __init__(self, source_path: str, tag: str, *, lenient: bool, default_max_tokens: int, stream: bool):
        self.source_path = source_path
        self.tag = tag
        self.lenient = lenient
        self.default_max_tokens = default_max_tokens
        self.streaming = stream and source_path == CHAT_PATH
        self.dropped: list[str] = []
        self.include_usage = False
        method = ("streamGenerateContent?alt=sse" if self.streaming else
                  "batchEmbedContents" if source_path == EMBED_PATH else "generateContent")
        #: The provider's path under its base URL, which already ends at its version (`…/v1beta`).
        self.target_path = f"{model_path(tag)}:{method}"

    def request(self, body: bytes) -> bytes:
        if self.source_path == CHAT_PATH:
            asked = json.loads(body)
            options = asked.get("stream_options") if isinstance(asked, dict) else None
            self.include_usage = isinstance(options, dict) and options.get("include_usage") is True
            out, self.dropped = chat_request(body, lenient=self.lenient, default_max_tokens=self.default_max_tokens)
        else:
            out, self.dropped = embed_request(body, self.tag, lenient=self.lenient)
        return out

    def response(self, body: bytes) -> bytes:
        if self.source_path == CHAT_PATH:
            return chat_response(body, self.tag)
        return embed_response(body, self.tag)

    def stream(self) -> ChatStream:
        return ChatStream(self.tag, self.include_usage)

    def error(self, body: bytes) -> bytes:
        return error_into(body)


def unsupported(source_path: str, body: bytes) -> list[str]:
    """What a request carries that its translation to Gemini could not, without translating it for
    a host — so the router knows before choosing one whether a Gemini host may take it."""
    try:
        if source_path == CHAT_PATH:
            return chat_request(body, lenient=True, default_max_tokens=1)[1]
        return embed_request(body, "x", lenient=True)[1]
    except Unsupported as refused:
        return refused.fields
    except (ValueError, TypeError, AttributeError):
        return ["the body (one JSON object is carried to Gemini; a form is not)"]
