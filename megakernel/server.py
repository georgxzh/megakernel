"""OpenAI-compatible HTTP server (standard library only).

Endpoints:

| Method | Path | |
|---|---|---|
| GET | `/health` | `{"status": "ok"}` |
| GET | `/v1/models` | the one loaded model |
| POST | `/v1/chat/completions` | chat; `stream: true` sends server-sent events |
| POST | `/v1/completions` | raw text completion (`prompt`: string or token ids) |

The engine runs batch 1: requests are served one at a time in arrival order (a lock), and
the engine's prefix cache makes follow-up turns of the same conversation cheap.

**Supported request fields**: `messages` / `prompt`, `max_tokens` (`max_completion_tokens`),
`temperature`, `top_p`, `top_k` (extension, at most 64 on the GPU), `seed`, `stop` (up to 4
strings), `stream`, `stream_options.include_usage`, `chat_template_kwargs.enable_thinking`
(Qwen3), and `n` = 1.

**Not supported**:
* Rejected with HTTP 400: `n` > 1, `logprobs`, `logit_bias`, tools / function calling,
  `response_format` other than text, `echo`, `suffix`, `best_of` > 1.
* Accepted but ignored, with a logged warning: `presence_penalty` / `frequency_penalty`
  (there is no on-GPU penalty support yet).

:class:`OpenAIApp` maps a request (method, path, headers, body) to a :class:`Response`
without any socket, so it is unit-tested directly. :func:`serve` is the thin
``http.server`` adapter.
"""

from __future__ import annotations

import hmac
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple, Union

from .runtime.engine import MegakernelError, SamplingParams
from .sched.config import LM_CANDIDATES_CAP
from .text.chat import ChatError
from .text.generate import ContextError, TextEngine

MAX_BODY = 16 << 20


class ApiError(Exception):
    def __init__(self, status: int, message: str, param: Optional[str] = None, code: Optional[str] = None,
                 kind: str = "invalid_request_error"):
        super().__init__(message)
        self.status, self.message, self.param, self.code, self.kind = status, message, param, code, kind

    def body(self) -> Dict[str, Any]:
        return {"error": {"message": self.message, "type": self.kind, "param": self.param, "code": self.code}}


@dataclass
class Response:
    status: int
    body: Union[bytes, Iterator[bytes]]
    headers: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def streaming(self) -> bool:
        return not isinstance(self.body, (bytes, bytearray))


def _json(status: int, obj: Any) -> Response:
    return Response(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                    [("Content-Type", "application/json")])


def _sse(obj: Any) -> bytes:
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n"


# ---- parameter parsing -------------------------------------------------------------------
def _num(req, key, lo, hi, default, integer=False):
    v = req.get(key, default)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (integer and not float(v).is_integer()):
        raise ApiError(400, f"'{key}' must be a {'integer' if integer else 'number'}", key)
    if not lo <= v <= hi:
        raise ApiError(400, f"'{key}' must be in [{lo}, {hi}]", key)
    return int(v) if integer else float(v)


def _stops(req) -> List[str]:
    s = req.get("stop")
    if s is None:
        return []
    if isinstance(s, str):
        s = [s]
    if not isinstance(s, list) or not all(isinstance(x, str) for x in s) or len(s) > 4:
        raise ApiError(400, "'stop' must be a string or a list of at most 4 strings", "stop")
    return [x for x in s if x]


class OpenAIApp:
    def __init__(self, te: TextEngine, model_name: str, api_key: Optional[str] = None,
                 default_max_tokens: int = 1024, log: Callable[[str], None] = lambda s: None):
        self.te, self.model_name, self.api_key = te, model_name, api_key
        self.default_max_tokens = default_max_tokens
        self.log = log
        self.lock = threading.Lock()
        self.created = int(time.time())

    # ---- dispatch ----
    def handle(self, method: str, path: str, headers: Mapping[str, str], body: bytes) -> Response:
        try:
            path = path.split("?", 1)[0].rstrip("/") or "/"
            if path == "/health" and method == "GET":
                return _json(200, {"status": "ok"})
            if path.startswith("/v1/"):
                self._auth(headers)
            if path == "/v1/models" and method == "GET":
                return _json(200, {"object": "list", "data": [self._model_card()]})
            if path == f"/v1/models/{self.model_name}" and method == "GET":
                return _json(200, self._model_card())
            if path in ("/v1/chat/completions", "/v1/completions"):
                if method != "POST":
                    raise ApiError(405, f"use POST for {path}", kind="invalid_request_error")
                req = self._parse(body)
                return self._chat(req) if path == "/v1/chat/completions" else self._completion(req)
            raise ApiError(404, f"unknown endpoint {method} {path}", kind="not_found_error")
        except ApiError as e:
            return _json(e.status, e.body())

    def _auth(self, headers: Mapping[str, str]):
        if not self.api_key:
            return
        h = {k.lower(): v for k, v in headers.items()}.get("authorization", "")
        if not (h.startswith("Bearer ") and hmac.compare_digest(h[7:].strip(), self.api_key)):
            raise ApiError(401, "invalid or missing API key", kind="authentication_error", code="invalid_api_key")

    def _model_card(self):
        return {"id": self.model_name, "object": "model", "created": self.created, "owned_by": "megakernel",
                "max_model_len": self.te.max_ctx}

    @staticmethod
    def _parse(body: bytes) -> Dict[str, Any]:
        if len(body) > MAX_BODY:
            raise ApiError(413, "request body too large")
        try:
            req = json.loads(body.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ApiError(400, f"invalid JSON body: {e}") from None
        if not isinstance(req, dict):
            raise ApiError(400, "the request body must be a JSON object")
        return req

    def _common(self, req) -> Tuple[SamplingParams, List[str], Optional[int], bool, bool]:
        if req.get("model") not in (None, "", self.model_name):
            self.log(f"request for model {req.get('model')!r}; serving {self.model_name!r}")
        if _num(req, "n", 1, 1, 1, integer=True) != 1:
            raise ApiError(400, "n > 1 is not supported", "n")
        for k in ("logprobs", "top_logprobs", "logit_bias", "echo", "suffix"):
            if req.get(k) not in (None, False, 0, {}, ""):
                raise ApiError(400, f"'{k}' is not supported", k, "unsupported_parameter")
        if _num(req, "best_of", 1, 1, 1, integer=True) != 1:
            raise ApiError(400, "best_of > 1 is not supported", "best_of")
        if req.get("tools") or req.get("functions") or req.get("tool_choice") not in (None, "none", "auto"):
            raise ApiError(400, "tools / function calling are not supported", "tools", "unsupported_parameter")
        rf = req.get("response_format")
        if rf not in (None, {}) and (not isinstance(rf, dict) or rf.get("type") != "text"):
            raise ApiError(400, "only response_format {'type': 'text'} is supported", "response_format")
        for k in ("presence_penalty", "frequency_penalty"):
            if _num(req, k, -2.0, 2.0, 0.0) != 0.0:
                self.log(f"warning: {k} is not supported and was ignored")
        temp = _num(req, "temperature", 0.0, 2.0, 1.0)
        top_p = _num(req, "top_p", 0.0, 1.0, 1.0)
        if top_p == 0.0:
            raise ApiError(400, "'top_p' must be > 0", "top_p")
        top_k = req.get("top_k", 0)
        if top_k is None or top_k == -1:
            top_k = 0
        top_k = _num({"top_k": top_k}, "top_k", 0, 1 << 30, 0, integer=True)
        if top_k > LM_CANDIDATES_CAP:
            self.log(f"warning: top_k={top_k} is capped at {LM_CANDIDATES_CAP}")
            top_k = LM_CANDIDATES_CAP
        seed = req.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ApiError(400, "'seed' must be an integer", "seed")
        sp = SamplingParams(temperature=temp, top_p=top_p, top_k=top_k, seed=seed, greedy=temp == 0.0)
        mt = req.get("max_completion_tokens", req.get("max_tokens"))
        if mt is not None:
            mt = _num({"max_tokens": mt}, "max_tokens", 1, 1 << 30, None, integer=True)
        stream = bool(req.get("stream", False))
        so = req.get("stream_options") or {}
        usage = bool(isinstance(so, dict) and so.get("include_usage"))
        return sp, _stops(req), mt, stream, usage

    # ---- endpoints ----
    def _chat(self, req) -> Response:
        sp, stops, mt, stream, usage = self._common(req)
        msgs = req.get("messages")
        if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) for m in msgs):
            raise ApiError(400, "'messages' must be a non-empty list of objects", "messages")
        kw = req.get("chat_template_kwargs") or {}
        think = bool(kw.get("enable_thinking", True)) if isinstance(kw, dict) else True
        try:
            ids = self.te.chat_prompt(msgs, enable_thinking=think)
        except ChatError as e:
            raise ApiError(400, str(e), "messages") from None
        except ContextError as e:
            raise ApiError(400, str(e), "messages") from None
        return self._run(ids, sp, stops, mt, stream, usage, chat=True)

    def _completion(self, req) -> Response:
        sp, stops, mt, stream, usage = self._common(req)
        p = req.get("prompt")
        if isinstance(p, list) and len(p) == 1 and isinstance(p[0], (str, list)):
            p = p[0]
        if isinstance(p, str):
            ids = self.te.text_prompt(p, add_bos=True)
        elif isinstance(p, list) and p and all(isinstance(t, int) and not isinstance(t, bool) for t in p):
            ids = list(p)
            if any(not 0 <= t < self.te.engine.mc.dims.vocab for t in ids):
                raise ApiError(400, "prompt token id outside the vocabulary", "prompt")
        else:
            raise ApiError(400, "'prompt' must be a string or a list of token ids (one prompt)", "prompt")
        if not ids:
            raise ApiError(400, "empty prompt", "prompt")
        return self._run(ids, sp, stops, mt, stream, usage, chat=False)

    def _run(self, ids, sp, stops, mt, stream, usage, chat: bool) -> Response:
        room = self.te.max_ctx - len(ids)
        if room < 1:
            raise ApiError(400, f"this request has {len(ids)} prompt tokens; the context holds "
                                f"{self.te.max_ctx} (prompt plus at least one new token)", "messages" if chat else "prompt",
                           "context_length_exceeded")
        max_tokens = min(mt or self.default_max_tokens, room)
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        if stream:
            return Response(200, self._stream(rid, created, ids, max_tokens, sp, stops, usage, chat),
                            [("Content-Type", "text/event-stream"), ("Cache-Control", "no-cache")])
        with self.lock:
            try:
                c = self.te.complete(ids, max_tokens, sp, stops)
            except MegakernelError as e:
                raise ApiError(500, str(e), kind="server_error") from None
        self.log(f"{rid}: {c.prompt_tokens} prompt ({c.cached_tokens} cached) + {c.completion_tokens} tokens, "
                 f"{c.finish_reason}, {c.seconds:.2f} s")
        u = self._usage(c)
        if chat:
            choice = {"index": 0, "message": {"role": "assistant", "content": c.text}, "logprobs": None,
                      "finish_reason": c.finish_reason}
            obj = "chat.completion"
        else:
            choice = {"index": 0, "text": c.text, "logprobs": None, "finish_reason": c.finish_reason}
            obj = "text_completion"
        return _json(200, {"id": rid, "object": obj, "created": created, "model": self.model_name,
                           "choices": [choice], "usage": u, "system_fingerprint": None})

    @staticmethod
    def _usage(c) -> Dict[str, Any]:
        return {"prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens,
                "total_tokens": c.prompt_tokens + c.completion_tokens,
                "prompt_tokens_details": {"cached_tokens": c.cached_tokens}}

    def _stream(self, rid, created, ids, max_tokens, sp, stops, usage, chat) -> Iterator[bytes]:
        obj = "chat.completion.chunk" if chat else "text_completion"

        def chunk(delta_text: Optional[str], finish: Optional[str], first: bool = False):
            if chat:
                delta: Dict[str, Any] = {}
                if first:
                    delta["role"] = "assistant"
                if delta_text is not None:
                    delta["content"] = delta_text
                ch = {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}
            else:
                ch = {"index": 0, "text": delta_text or "", "logprobs": None, "finish_reason": finish}
            return _sse({"id": rid, "object": obj, "created": created, "model": self.model_name, "choices": [ch]})

        with self.lock:  # held until the stream ends or the client goes away (generator closed)
            gen = self.te.stream(ids, max_tokens, sp, stops)
            try:
                if chat:
                    yield chunk("", None, first=True)
                for ck in gen:
                    if ck.text:
                        yield chunk(ck.text, None)
                    if ck.finish_reason is not None:
                        yield chunk(None if chat else "", ck.finish_reason)
            except MegakernelError as e:
                yield _sse(ApiError(500, str(e), kind="server_error").body())
                return
            finally:
                gen.close()
            c = self.te.last
            if c is not None:
                self.log(f"{rid}: {c.prompt_tokens} prompt ({c.cached_tokens} cached) + {c.completion_tokens} "
                         f"tokens, {c.finish_reason}, {c.seconds:.2f} s (stream)")
                if usage:
                    yield _sse({"id": rid, "object": obj, "created": created, "model": self.model_name,
                                "choices": [], "usage": self._usage(c)})
        yield b"data: [DONE]\n\n"


# ---- http.server adapter -----------------------------------------------------------------
def make_server(app: OpenAIApp, host: str = "127.0.0.1", port: int = 8000):
    """A ThreadingHTTPServer for ``app`` (not started; call ``serve_forever``)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "megakernel"

        def _go(self, method: str):
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                resp = _json(413, ApiError(413, "request body too large").body())
                self.close_connection = True
            else:
                body = self.rfile.read(n) if n else b""
                resp = app.handle(method, self.path, dict(self.headers.items()), body)
            self.send_response(resp.status)
            for k, v in resp.headers:
                self.send_header(k, v)
            if not resp.streaming:
                self.send_header("Content-Length", str(len(resp.body)))
                self.end_headers()
                self.wfile.write(resp.body)
                return
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            it = resp.body
            try:
                for part in it:
                    self.wfile.write(part)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                app.log("client disconnected; generation stopped")
            finally:
                it.close()

        def do_GET(self):
            self._go("GET")

        def do_POST(self):
            self._go("POST")

        def log_message(self, fmt, *args):
            app.log("%s %s" % (self.address_string(), fmt % args))

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv
