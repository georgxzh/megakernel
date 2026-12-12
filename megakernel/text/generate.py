"""Text-level generation on top of :class:`megakernel.runtime.Engine`.

The engine works in token ids and stops on stop *tokens* (on the GPU). This layer adds:

* **Prompts**: plain text, or chat messages rendered with the model's chat format.
* **Streaming text**: UTF-8 sequences split across tokens are held back until complete.
* **Stop strings**: matched on the host, in the decoded text. Text that could still turn into
  a stop string is held back while streaming, so a stop string never reaches the client even
  when it spans several tokens.
* **Finish reasons**:
  * ``stop``: a stop token or stop string.
  * ``length``: ``max_tokens`` was reached, or the context is full.
* **Context checks**: a prompt that does not leave room for one new token raises
  :class:`ContextError`. Chat histories can be trimmed to fit with ``chat.fit_messages``.

The engine keeps the KV cache of the previous request and reuses the longest common prefix
(``Engine.generate``). Multi-turn chats and repeated system prompts therefore only prefill
what changed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

from ..runtime.engine import Engine, SamplingParams
from ..runtime.structs import MK_MAX_STOP
from .chat import ChatFormat, detect_format, fit_messages
from .tokenizer import Tokenizer


class ContextError(ValueError):
    pass


@dataclass
class Chunk:
    text: str
    finish_reason: Optional[str] = None  # set on the last chunk


@dataclass
class Completion:
    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0
    tokens: List[int] = field(default_factory=list)
    seconds: float = 0.0


class TextEngine:
    """Tokenizer + chat format + engine. Not thread-safe: serialize calls (the server holds
    a lock)."""

    def __init__(self, engine: Engine, tokenizer: Tokenizer, chat_format: Optional[ChatFormat] = None,
                 auto_chat_format: bool = True):
        self.engine, self.tok = engine, tokenizer
        if chat_format is None and auto_chat_format:
            chat_format = detect_format(tokenizer.chat_template, tokenizer.bos_token)
        self.chat_format = chat_format
        if tokenizer.vocab_size > engine.mc.dims.vocab:
            raise ValueError(f"tokenizer has {tokenizer.vocab_size} tokens, the model only {engine.mc.dims.vocab}")
        self.last: Optional[Completion] = None

    # ---- properties ----
    @property
    def max_ctx(self) -> int:
        return self.engine.cfg.max_ctx

    def default_stop_ids(self) -> List[int]:
        """The model's EOS ids plus the chat format's end-of-turn token."""
        ids = list(self.engine.mc.eos_token_ids)
        for t in (self.tok.eos_token, self.chat_format.end_of_turn if self.chat_format else None):
            tid = self.tok.token_id(t) if t else None
            if tid is not None and tid not in ids:
                ids.append(tid)
        return ids[:MK_MAX_STOP]

    # ---- prompts ----
    def chat_prompt(self, messages: Sequence[Mapping[str, Any]], enable_thinking: bool = True,
                    date_string: Optional[str] = None) -> List[int]:
        if self.chat_format is None:
            raise ContextError("this model has no chat template (a base model?); use a raw completion")
        text = self.chat_format.render(messages, True, enable_thinking, date_string)
        return self.tok.encode(text, add_special_tokens=False)

    def fit_chat(self, messages: List[Dict[str, Any]], reserve: int, enable_thinking: bool = True,
                 date_string: Optional[str] = None) -> List[Dict[str, Any]]:
        """Drop the oldest turns until the prompt leaves ``reserve`` tokens of context."""
        budget = self.max_ctx - max(1, reserve)
        return fit_messages(messages, lambda m: len(self.chat_prompt(m, enable_thinking, date_string)), budget)

    def text_prompt(self, text: str, add_bos: bool = True) -> List[int]:
        return self.tok.encode(text, add_special_tokens=add_bos)

    # ---- generation ----
    def stream(self, prompt_ids: Sequence[int], max_tokens: int, sampling: Optional[SamplingParams] = None,
               stop: Sequence[str] = (), stop_ids: Optional[Sequence[int]] = None,
               skip_special_tokens: bool = True) -> Iterator[Chunk]:
        """Yield text chunks; the last one carries ``finish_reason``. ``self.last`` holds the
        :class:`Completion` once the generator has finished (or was closed)."""
        prompt_ids = list(prompt_ids)
        if len(prompt_ids) >= self.max_ctx:
            raise ContextError(f"the prompt has {len(prompt_ids)} tokens; the context holds {self.max_ctx} "
                               "(prompt plus at least one new token)")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        stops = [s for s in stop if s]
        sids = list(self.default_stop_ids() if stop_ids is None else stop_ids)
        return self._stream(prompt_ids, max_tokens, sampling or SamplingParams(), stops, sids, skip_special_tokens)

    def _stream(self, prompt_ids, max_tokens, sp, stops, sids, skip) -> Iterator[Chunk]:
        t0 = time.perf_counter()
        dec = self.tok.stream_decoder(skip_special_tokens=skip)
        text, sent = "", 0
        maxlen = max((len(s) for s in stops), default=0)
        gen = self.engine.generate(prompt_ids, max_tokens, sp, stop_ids=sids)
        out_tokens: List[int] = []
        finish = "length"
        comp = Completion("", "length", len(prompt_ids), 0)
        self.last = comp
        try:
            for tok in gen:
                out_tokens.append(tok)
                comp.cached_tokens = self.engine.stats["cached_tokens"]
                if tok in sids:
                    finish = "stop"
                    break
                text += dec.feed(tok)
                if stops:
                    lo = max(0, sent - maxlen + 1)
                    hit = min((i for i in (text.find(s, lo) for s in stops) if i >= 0), default=-1)
                    if hit >= 0:
                        text = text[:hit]
                        finish = "stop"
                        break
                    safe = len(text) - _holdback(text, stops)
                else:
                    safe = len(text)
                if safe > sent:
                    yield Chunk(text[sent:safe])
                    sent = safe
            else:
                text += dec.flush()
        finally:
            gen.close()  # the engine keeps exactly the tokens produced so far
            comp.text, comp.finish_reason = text, finish
            comp.tokens, comp.completion_tokens = out_tokens, len(out_tokens)
            comp.seconds = time.perf_counter() - t0
        yield Chunk(text[sent:], finish)

    def complete(self, prompt_ids: Sequence[int], max_tokens: int, sampling: Optional[SamplingParams] = None,
                 stop: Sequence[str] = (), stop_ids: Optional[Sequence[int]] = None,
                 skip_special_tokens: bool = True) -> Completion:
        for _ in self.stream(prompt_ids, max_tokens, sampling, stop, stop_ids, skip_special_tokens):
            pass
        assert self.last is not None
        return self.last


def _holdback(text: str, stops: Sequence[str]) -> int:
    """Length of the longest suffix of ``text`` that is a proper prefix of a stop string."""
    best = 0
    for s in stops:
        for k in range(min(len(s) - 1, len(text)), best, -1):
            if text.endswith(s[:k]):
                best = k
                break
    return best


def load_text_engine(model_path: str, device=None, config=None, tokenizer_path: Optional[str] = None) -> TextEngine:
    """Engine + tokenizer from a HF directory or a ``.gguf`` file."""
    from ..runtime.engine import open_engine
    from .tokenizer import load_tokenizer

    tok = load_tokenizer(tokenizer_path or model_path)
    eng = open_engine(model_path, device, config)
    return TextEngine(eng, tok)
