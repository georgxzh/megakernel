"""Chat prompt formats for the supported models (standard library only).

HF models ship their chat template as Jinja. There is no Jinja engine here (no installs), so
the official templates of the supported families are reimplemented, without tool calling:

| Name | Models | Recognized by |
|---|---|---|
| ``chatml`` | Qwen2 / Qwen2.5 | ``<|im_start|>`` without ``<think>``; the default system prompt is read from the template |
| ``qwen3`` | Qwen3 | ``<|im_start|>`` with ``<think>`` / ``enable_thinking`` |
| ``llama3`` | Llama 3.1 / 3.2 | ``<|start_header_id|>`` with "Cutting Knowledge Date" |
| ``llama3-plain`` | Llama 3 | ``<|start_header_id|>`` without the date header |

If the template is not recognized and ``jinja2`` happens to be importable, the model's own
template is rendered with it (that path is **untested**). Otherwise :class:`ChatError` is
raised.

Each reimplementation follows its template as published at the time of writing. They are
checked by the tests against hand-written expected strings, not against HF's
``apply_chat_template`` (that needs ``transformers``; see docs/SETUP_LATER.md).
"""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence


class ChatError(ValueError):
    pass


ROLES = ("system", "user", "assistant", "tool")
QWEN25_DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


@dataclass
class ChatFormat:
    name: str
    default_system: Optional[str] = None  # chatml
    bos_token: str = ""
    template: Optional[str] = None  # jinja fallback
    end_of_turn: Optional[str] = None  # the token that ends an assistant turn

    def render(self, messages: Sequence[Mapping[str, Any]], add_generation_prompt: bool = True,
               enable_thinking: bool = True, date_string: Optional[str] = None) -> str:
        msgs = [_check(m) for m in messages]
        if not msgs:
            raise ChatError("no messages")
        if self.name == "chatml":
            return _chatml(msgs, self.default_system, add_generation_prompt)
        if self.name == "qwen3":
            return _qwen3(msgs, add_generation_prompt, enable_thinking)
        if self.name in ("llama3", "llama3-plain"):
            return _llama3(msgs, self.bos_token, add_generation_prompt, date_string, self.name == "llama3")
        if self.name == "jinja":
            return _jinja(self.template or "", msgs, self.bos_token, add_generation_prompt, enable_thinking,
                          date_string)
        raise ChatError(f"unknown chat format {self.name!r}")


def _check(m: Mapping[str, Any]) -> Dict[str, Any]:
    role = m.get("role")
    if role not in ROLES:
        raise ChatError(f"message role {role!r} is not supported ({', '.join(ROLES)})")
    c = m.get("content")
    if c is None:
        c = ""
    if isinstance(c, list):  # OpenAI content parts: text only
        texts = []
        for part in c:
            if not isinstance(part, Mapping) or part.get("type") != "text":
                raise ChatError("only text content parts are supported")
            texts.append(str(part.get("text", "")))
        c = "".join(texts)
    if not isinstance(c, str):
        raise ChatError("message content must be a string")
    if m.get("tool_calls"):
        raise ChatError("tool calls are not supported")
    out = {"role": role, "content": c}
    if isinstance(m.get("reasoning_content"), str):
        out["reasoning_content"] = m["reasoning_content"]
    return out


def _tool_block(msgs, i, content, out):
    """Qwen templates: consecutive tool messages share one user turn."""
    if i == 0 or msgs[i - 1]["role"] != "tool":
        out.append("<|im_start|>user")
    out.append("\n<tool_response>\n" + content + "\n</tool_response>")
    if i == len(msgs) - 1 or msgs[i + 1]["role"] != "tool":
        out.append("<|im_end|>\n")


def _chatml(msgs, default_system, gen) -> str:
    out = []
    if msgs[0]["role"] == "system":
        out.append("<|im_start|>system\n" + msgs[0]["content"] + "<|im_end|>\n")
    elif default_system is not None:
        out.append("<|im_start|>system\n" + default_system + "<|im_end|>\n")
    for i, m in enumerate(msgs):
        r = m["role"]
        if r == "user" or (r == "system" and i > 0) or r == "assistant":
            out.append("<|im_start|>" + r + "\n" + m["content"] + "<|im_end|>\n")
        elif r == "tool":
            _tool_block(msgs, i, m["content"], out)
    if gen:
        out.append("<|im_start|>assistant\n")
    return "".join(out)


def _qwen3(msgs, gen, enable_thinking) -> str:
    out = []
    if msgs[0]["role"] == "system":
        out.append("<|im_start|>system\n" + msgs[0]["content"] + "<|im_end|>\n")
    last_query = len(msgs) - 1
    for i in range(len(msgs) - 1, -1, -1):
        m = msgs[i]
        c = m["content"]
        if m["role"] == "user" and not (c.startswith("<tool_response>") and c.endswith("</tool_response>")):
            last_query = i
            break
    for i, m in enumerate(msgs):
        r, content = m["role"], m["content"]
        if r == "user" or (r == "system" and i > 0):
            out.append("<|im_start|>" + r + "\n" + content + "<|im_end|>\n")
        elif r == "assistant":
            reasoning = m.get("reasoning_content")
            if reasoning is None:
                reasoning = ""
                if "</think>" in content:
                    reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                    content = content.split("</think>")[-1].lstrip("\n")
            if i > last_query and (i == len(msgs) - 1 or reasoning):
                out.append("<|im_start|>" + r + "\n<think>\n" + reasoning.strip("\n") + "\n</think>\n\n"
                           + content.lstrip("\n"))
            else:
                out.append("<|im_start|>" + r + "\n" + content)
            out.append("<|im_end|>\n")
        elif r == "tool":
            _tool_block(msgs, i, content, out)
    if gen:
        out.append("<|im_start|>assistant\n")
        if not enable_thinking:
            out.append("<think>\n\n</think>\n\n")
    return "".join(out)


def _llama3(msgs, bos, gen, date_string, date_header) -> str:
    out = [bos]
    if not date_header:
        for m in msgs:
            r = "ipython" if m["role"] == "tool" else m["role"]
            out.append("<|start_header_id|>" + r + "<|end_header_id|>\n\n" + m["content"].strip() + "<|eot_id|>")
        if gen:
            out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(out)
    if date_string is None:
        date_string = _dt.date.today().strftime("%d %b %Y")  # strftime_now("%d %b %Y")
    system = ""
    if msgs[0]["role"] == "system":
        system = msgs[0]["content"].strip()
        msgs = msgs[1:]
    out.append("<|start_header_id|>system<|end_header_id|>\n\n")
    out.append("Cutting Knowledge Date: December 2023\n")
    out.append("Today Date: " + date_string + "\n\n")
    out.append(system)
    out.append("<|eot_id|>")
    for m in msgs:
        if m["role"] == "tool":
            out.append("<|start_header_id|>ipython<|end_header_id|>\n\n" + m["content"] + "<|eot_id|>")
        else:
            out.append("<|start_header_id|>" + m["role"] + "<|end_header_id|>\n\n" + m["content"].strip()
                       + "<|eot_id|>")
    if gen:
        out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    return "".join(out)


def _jinja(template, msgs, bos, gen, enable_thinking, date_string) -> str:  # UNTESTED (no jinja2 here)
    try:
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError:
        raise ChatError("this chat template is not built in and jinja2 is not installed") from None
    import json

    def raise_exception(msg):
        raise ChatError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: _dt.datetime.now().strftime(fmt)
    kw = dict(messages=msgs, bos_token=bos, add_generation_prompt=gen, enable_thinking=enable_thinking)
    if date_string is not None:
        kw["date_string"] = date_string
    return env.from_string(template).render(**kw)


_DEFAULT_SYS_RE = re.compile(r"<\|im_start\|>system\\n([^'\"{}<]+)<\|im_end\|>")


def detect_format(template: Optional[str], bos_token: Optional[str] = None) -> Optional[ChatFormat]:
    """The chat format for a model's template (None when the model has no template, e.g. a
    base model; generation then works on raw text)."""
    if not template:
        return None
    if "<|start_header_id|>" in template:
        name = "llama3" if "Cutting Knowledge Date" in template else "llama3-plain"
        return ChatFormat(name, bos_token=bos_token or "<|begin_of_text|>", end_of_turn="<|eot_id|>")
    if "<|im_start|>" in template:
        if "<think>" in template or "enable_thinking" in template:
            return ChatFormat("qwen3", end_of_turn="<|im_end|>")
        m = _DEFAULT_SYS_RE.search(template)
        return ChatFormat("chatml", default_system=m.group(1) if m else None, end_of_turn="<|im_end|>")
    return ChatFormat("jinja", bos_token=bos_token or "", template=template)


def fit_messages(messages: List[Dict[str, Any]], count_tokens, budget: int) -> List[Dict[str, Any]]:
    """Drop the oldest non-system messages until the rendered prompt fits ``budget`` tokens
    (``count_tokens(messages) -> int``). The system message and the last message are kept;
    raises ChatError if even that does not fit."""
    msgs = list(messages)
    while count_tokens(msgs) > budget:
        first = 1 if msgs and msgs[0]["role"] == "system" else 0
        if len(msgs) - first <= 1:
            raise ChatError(f"the last message alone does not fit the context ({budget} tokens)")
        del msgs[first]
        # never start the history with an assistant or tool turn
        while len(msgs) - first > 1 and msgs[first]["role"] in ("assistant", "tool"):
            del msgs[first]
    return msgs
