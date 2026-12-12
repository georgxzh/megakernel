"""Byte-level BPE tokenizer (standard library only).

Covers the tokenizers of the supported models (Qwen2.5, Qwen3 and Llama 3.x all use
GPT-2-style byte-level BPE with a regex pre-tokenizer). It is loaded from:

* a Hugging Face ``tokenizer.json`` (+ ``tokenizer_config.json`` for the chat template and
  special-token names), or
* GGUF metadata (``tokenizer.ggml.*``, model ``gpt2``).

Behaviour follows HF ``tokenizers``:

1. **Added tokens.** The text is split on added tokens first (longest match, with their
   ``lstrip``/``rstrip`` flags).
2. **Normalizer.** Other segments get the normalizer: NFC for Qwen, none for Llama 3.
3. **Pre-tokenizer.** The ``Split`` regex is applied with ``Isolated`` behaviour.
4. **Byte-level BPE.** Each piece is mapped to the GPT-2 byte alphabet, then merged by rank.
   With ``ignore_merges`` (Llama 3), a piece that is itself in the vocabulary is one token.

**The regex.** Python's ``re`` has no ``\\p{L}`` / ``\\p{N}``, so the patterns are translated.
These two classes are generated from ``unicodedata`` categories. ``\\s`` becomes the Unicode
``White_Space`` set, which is what Oniguruma uses; Python's own ``\\s`` adds U+001C..U+001F.
Differences from the Rust implementation can come only from the Unicode version and from
characters this translation treats differently. That is not verified against HF
``tokenizers``, which is not installed here. ``docs/SETUP_LATER.md`` lists the comparison to
run.
"""

from __future__ import annotations

import codecs
import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


class TokenizerError(ValueError):
    pass


# ---- pre-tokenizer patterns (as written in tokenizer.json / llama.cpp) ----
PAT_GPT2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
PAT_LLAMA3 = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*"
              r"|\s*[\r\n]+|\s+(?!\S)|\s+")
PAT_QWEN2 = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
             r"|\s*[\r\n]+|\s+(?!\S)|\s+")
GGUF_PRE = {"llama-bpe": (PAT_LLAMA3, True), "llama3": (PAT_LLAMA3, True), "qwen2": (PAT_QWEN2, False),
            "default": (PAT_GPT2, False), "gpt-2": (PAT_GPT2, False)}

# Unicode White_Space (what Oniguruma's \s matches)
_WS = "\t\n\x0b\x0c\r \x85\xa0  -     　"


def _build_classes() -> Dict[str, str]:
    """One pass over all code points: range lists for general categories L* and N*."""
    cat = unicodedata.category
    out: Dict[str, List[str]] = {"L": [], "N": []}
    cur, start = None, 0
    for c in range(0x110001):
        k = cat(chr(c))[0] if c < 0x110000 else None
        if k not in out:
            k = None
        if k != cur:
            if cur is not None:
                a, b = start, c - 1
                out[cur].append(_esc(a) if a == b else f"{_esc(a)}-{_esc(b)}")
            cur, start = k, c
    return {k: "".join(v) for k, v in out.items()}


def _esc(c: int) -> str:
    return f"\\U{c:08x}"


_CLASSES: Dict[str, str] = {}


def _unicode_class(name: str) -> str:
    """Body (without brackets) of the character class for \\p{L} or \\p{N}."""
    if not _CLASSES:
        _CLASSES.update(_build_classes())
    return _CLASSES[name]


def translate_pattern(pat: str) -> str:
    """Rewrite a tokenizers/Oniguruma pattern into Python ``re`` syntax: \\p{L}, \\p{N},
    \\s and \\S (inside and outside character classes)."""
    out = []
    i, depth = 0, 0
    while i < len(pat):
        c = pat[i]
        if c == "\\" and i + 1 < len(pat):
            nxt = pat[i + 1]
            if nxt == "p" and pat.startswith("{", i + 2):
                j = pat.index("}", i)
                name = pat[i + 3:j]
                if name not in ("L", "N"):
                    raise TokenizerError(f"unsupported Unicode class \\p{{{name}}} in pre-tokenizer pattern")
                body = _unicode_class(name)
                out.append(body if depth else f"[{body}]")
                i = j + 1
                continue
            if nxt == "s":
                out.append(_WS if depth else f"[{_WS}]")
                i += 2
                continue
            if nxt == "S":
                if depth:
                    raise TokenizerError("\\S inside a character class is not supported")
                out.append(f"[^{_WS}]")
                i += 2
                continue
            if nxt in "PdDwW":
                raise TokenizerError(f"unsupported escape \\{nxt} in pre-tokenizer pattern")
            out.append(pat[i:i + 2])
            i += 2
            continue
        if c == "[" and depth == 0:
            depth = 1
            out.append(c)
            if pat.startswith("^", i + 1):
                out.append("^")
                i += 1
            i += 1
            continue
        if c == "]" and depth:
            depth = 0
        out.append(c)
        i += 1
    return "".join(out)


_COMPILED: Dict[str, "re.Pattern"] = {}


def compile_pattern(pat: str) -> "re.Pattern":
    if pat not in _COMPILED:
        _COMPILED[pat] = re.compile(translate_pattern(pat))
    return _COMPILED[pat]


def bytes_to_unicode() -> Dict[int, str]:
    """GPT-2's reversible byte -> printable character map."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_ENC = bytes_to_unicode()
BYTE_DEC = {v: k for k, v in BYTE_ENC.items()}


@dataclass
class AddedToken:
    content: str
    id: int
    special: bool = True
    lstrip: bool = False
    rstrip: bool = False
    normalized: bool = False


@dataclass
class Tokenizer:
    vocab: Dict[str, int]
    merges: List[Tuple[str, str]]
    added: List[AddedToken] = field(default_factory=list)
    pattern: str = PAT_GPT2
    nfc: bool = False
    ignore_merges: bool = False
    bos_token: Optional[str] = None
    eos_token: Optional[str] = None
    add_bos: bool = False
    chat_template: Optional[str] = None

    def __post_init__(self):
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        size = max(list(self.vocab.values()) + [a.id for a in self.added] + [-1]) + 1
        self.id_to_token: List[Optional[str]] = [None] * size
        for t, i in self.vocab.items():
            self.id_to_token[i] = t
        self.added_by_id: Dict[int, AddedToken] = {}
        for a in self.added:
            self.id_to_token[a.id] = a.content
            self.added_by_id[a.id] = a
        self.added_by_content = {a.content: a for a in self.added}
        self.special_ids = {a.id for a in self.added if a.special}
        self._re = compile_pattern(self.pattern)
        if self.added:
            alts = sorted((a.content for a in self.added), key=len, reverse=True)
            self._added_re = re.compile("|".join(re.escape(a) for a in alts))
        else:
            self._added_re = None
        self._cache: Dict[str, Tuple[int, ...]] = {}
        for b, ch in BYTE_ENC.items():
            if ch not in self.vocab:
                raise TokenizerError(f"byte-level vocabulary lacks the token for byte 0x{b:02x}")

    # ---- properties ----
    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def token_id(self, content: str) -> Optional[int]:
        a = self.added_by_content.get(content)
        if a is not None:
            return a.id
        return self.vocab.get(content)

    @property
    def bos_id(self) -> Optional[int]:
        return self.token_id(self.bos_token) if self.bos_token else None

    @property
    def eos_id(self) -> Optional[int]:
        return self.token_id(self.eos_token) if self.eos_token else None

    # ---- encoding ----
    def _bpe(self, piece: str) -> Tuple[int, ...]:
        hit = self._cache.get(piece)
        if hit is not None:
            return hit
        word = "".join(BYTE_ENC[b] for b in piece.encode("utf-8"))
        if self.ignore_merges and word in self.vocab:
            out = (self.vocab[word],)
        else:
            syms = list(word)
            ranks = self.ranks
            while len(syms) > 1:
                best, bi = None, -1
                for i in range(len(syms) - 1):
                    r = ranks.get((syms[i], syms[i + 1]))
                    if r is not None and (best is None or r < best):
                        best, bi = r, i
                if best is None:
                    break
                a, b = syms[bi], syms[bi + 1]
                merged = []
                i = 0
                while i < len(syms):
                    if i < len(syms) - 1 and syms[i] == a and syms[i + 1] == b:
                        merged.append(a + b)
                        i += 2
                    else:
                        merged.append(syms[i])
                        i += 1
                syms = merged
            try:
                out = tuple(self.vocab[s] for s in syms)
            except KeyError as e:
                raise TokenizerError(f"merge result {e} is not in the vocabulary") from None
        if len(self._cache) < 100_000:
            self._cache[piece] = out
        return out

    def _encode_plain(self, text: str, out: List[int]):
        if not text:
            return
        if self.nfc:
            text = unicodedata.normalize("NFC", text)
        pos = 0
        for m in self._re.finditer(text):
            if m.start() > pos:  # "Isolated": gaps are pieces too
                out.extend(self._bpe(text[pos:m.start()]))
            if m.end() > m.start():
                out.extend(self._bpe(m.group()))
            pos = m.end()
        if pos < len(text):
            out.extend(self._bpe(text[pos:]))

    def encode(self, text: str, add_special_tokens: bool = False, split_special: bool = True) -> List[int]:
        """``add_special_tokens`` prepends BOS where the tokenizer's post-processor does
        (Llama 3); chat prompts are encoded without it because the template writes BOS.
        ``split_special=False`` treats added-token text as plain text (no injection of
        control tokens from untrusted input)."""
        out: List[int] = []
        if add_special_tokens and self.add_bos and self.bos_id is not None:
            out.append(self.bos_id)
        if not split_special or self._added_re is None:
            self._encode_plain(text, out)
            return out
        segs: List[Tuple[str, Optional[AddedToken]]] = []
        pos = 0
        for m in self._added_re.finditer(text):
            segs.append((text[pos:m.start()], None))
            segs.append((m.group(), self.added_by_content[m.group()]))
            pos = m.end()
        segs.append((text[pos:], None))
        for i, (s, a) in enumerate(segs):  # lstrip / rstrip eat whitespace next to the token
            if a is None:
                continue
            if a.lstrip and i > 0 and segs[i - 1][1] is None:
                segs[i - 1] = (segs[i - 1][0].rstrip(), None)
            if a.rstrip and i + 1 < len(segs) and segs[i + 1][1] is None:
                segs[i + 1] = (segs[i + 1][0].lstrip(), None)
        for s, a in segs:
            if a is not None:
                out.append(a.id)
            else:
                self._encode_plain(s, out)
        return out

    # ---- decoding ----
    def token_bytes(self, tid: int) -> bytes:
        if not 0 <= tid < len(self.id_to_token) or self.id_to_token[tid] is None:
            return b""
        a = self.added_by_id.get(tid)
        if a is not None:
            return a.content.encode("utf-8")
        t = self.id_to_token[tid]
        try:
            return bytes(BYTE_DEC[ch] for ch in t)
        except KeyError:
            return t.encode("utf-8")

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        buf = b"".join(self.token_bytes(i) for i in ids
                       if not (skip_special_tokens and i in self.special_ids))
        return buf.decode("utf-8", errors="replace")

    def stream_decoder(self, skip_special_tokens: bool = False) -> "StreamDecoder":
        return StreamDecoder(self, skip_special_tokens)

    # ---- loading ----
    @classmethod
    def from_hf(cls, tokenizer_json: Mapping[str, Any], tokenizer_config: Optional[Mapping[str, Any]] = None
                ) -> "Tokenizer":
        tj, tc = tokenizer_json, tokenizer_config or {}
        model = tj.get("model") or {}
        if model.get("type", "BPE") != "BPE":
            raise TokenizerError(f"tokenizer model {model.get('type')!r} is not supported (byte-level BPE only)")
        if model.get("byte_fallback"):
            raise TokenizerError("byte_fallback BPE (SentencePiece-style) is not supported")
        merges = []
        for m in model.get("merges", []):
            a, b = m.split(" ", 1) if isinstance(m, str) else m
            merges.append((a, b))
        pattern, byte_level = _parse_pre_tokenizer(tj.get("pre_tokenizer"))
        if not byte_level:
            raise TokenizerError("only byte-level pre-tokenizers are supported")
        nfc = _parse_normalizer(tj.get("normalizer"))
        added = [AddedToken(a["content"], int(a["id"]), bool(a.get("special", False)), bool(a.get("lstrip", False)),
                            bool(a.get("rstrip", False)), bool(a.get("normalized", False)))
                 for a in tj.get("added_tokens", [])]
        bos = _tok_name(tc.get("bos_token"))
        eos = _tok_name(tc.get("eos_token"))
        add_bos = _post_processor_bos(tj.get("post_processor"))
        if add_bos is None:
            add_bos = bool(tc.get("add_bos_token", False))
        if add_bos and bos is None:
            bos = _post_processor_bos_name(tj.get("post_processor"))
        tpl = tc.get("chat_template")
        if isinstance(tpl, list):  # [{"name": "default", "template": ...}, ...]
            named = {t.get("name"): t.get("template") for t in tpl}
            tpl = named.get("default") or (tpl[0].get("template") if tpl else None)
        return cls(vocab=dict(model["vocab"]), merges=merges, added=added, pattern=pattern, nfc=nfc,
                   ignore_merges=bool(model.get("ignore_merges", False)), bos_token=bos, eos_token=eos,
                   add_bos=add_bos, chat_template=tpl)

    @classmethod
    def from_dir(cls, path: str) -> "Tokenizer":
        tjp = os.path.join(path, "tokenizer.json")
        if not os.path.isfile(tjp):
            raise TokenizerError(f"{path}: no tokenizer.json (only HF fast-tokenizer files are supported)")
        with open(tjp, encoding="utf-8") as fh:
            tj = json.load(fh)
        tc = {}
        tcp = os.path.join(path, "tokenizer_config.json")
        if os.path.isfile(tcp):
            with open(tcp, encoding="utf-8") as fh:
                tc = json.load(fh)
        tok = cls.from_hf(tj, tc)
        if tok.chat_template is None:
            jp = os.path.join(path, "chat_template.jinja")
            if os.path.isfile(jp):
                with open(jp, encoding="utf-8") as fh:
                    tok.chat_template = fh.read()
        return tok

    @classmethod
    def from_gguf(cls, metadata: Mapping[str, Any]) -> "Tokenizer":
        md = metadata
        kind = md.get("tokenizer.ggml.model")
        if kind != "gpt2":
            raise TokenizerError(f"GGUF tokenizer model {kind!r} is not supported (gpt2 / byte-level BPE only)")
        tokens = list(md["tokenizer.ggml.tokens"])
        types = list(md.get("tokenizer.ggml.token_type", [1] * len(tokens)))
        pre = md.get("tokenizer.ggml.pre", "default")
        if pre not in GGUF_PRE:
            raise TokenizerError(f"GGUF pre-tokenizer {pre!r} is not supported ({', '.join(GGUF_PRE)})")
        pattern, ignore = GGUF_PRE[pre]
        vocab, added = {}, []
        for i, (t, ty) in enumerate(zip(tokens, types)):
            if ty in (3, 4):  # control, user-defined: matched before pre-tokenization
                added.append(AddedToken(t, i, special=(ty == 3)))
            else:
                vocab[t] = i
        merges = [tuple(m.split(" ", 1)) for m in md.get("tokenizer.ggml.merges", [])]

        def name(key):
            i = md.get(key)
            return tokens[int(i)] if i is not None and 0 <= int(i) < len(tokens) else None

        return cls(vocab=vocab, merges=merges, added=added, pattern=pattern, nfc=(pre == "qwen2"),
                   ignore_merges=ignore, bos_token=name("tokenizer.ggml.bos_token_id"),
                   eos_token=name("tokenizer.ggml.eos_token_id"),
                   add_bos=bool(md.get("tokenizer.ggml.add_bos_token", False)),
                   chat_template=md.get("tokenizer.chat_template"))


def _tok_name(v) -> Optional[str]:
    if isinstance(v, dict):
        return v.get("content")
    return v


def _parse_normalizer(n) -> bool:
    if n is None:
        return False
    t = n.get("type")
    if t == "NFC":
        return True
    if t == "Sequence":
        parts = [_parse_normalizer(x) for x in n.get("normalizers", [])]
        return any(parts)
    raise TokenizerError(f"normalizer {t!r} is not supported (NFC or none)")


def _parse_pre_tokenizer(p) -> Tuple[str, bool]:
    if p is None:
        raise TokenizerError("tokenizer.json has no pre_tokenizer")
    t = p.get("type")
    if t == "ByteLevel":
        if p.get("add_prefix_space"):
            raise TokenizerError("ByteLevel add_prefix_space is not supported")
        return (PAT_GPT2 if p.get("use_regex", True) else None), True
    if t == "Split":
        if p.get("behavior") != "Isolated" or p.get("invert"):
            raise TokenizerError(f"Split behaviour {p.get('behavior')!r}/invert is not supported")
        pat = p.get("pattern", {})
        if "Regex" not in pat:
            raise TokenizerError("Split with a string pattern is not supported")
        return pat["Regex"], False
    if t == "Sequence":
        pattern, byte_level = None, False
        for sub in p.get("pretokenizers", []):
            sp, bl = _parse_pre_tokenizer(sub)
            if sp is not None:
                if pattern is not None:
                    raise TokenizerError("more than one splitting pre-tokenizer")
                pattern = sp
            byte_level = byte_level or bl
        if pattern is None:
            raise TokenizerError("no splitting pre-tokenizer")
        return pattern, byte_level
    raise TokenizerError(f"pre_tokenizer {t!r} is not supported")


def _template_single(pp):
    if pp is None:
        return None
    if pp.get("type") == "TemplateProcessing":
        return pp.get("single", [])
    if pp.get("type") == "Sequence":
        for sub in pp.get("processors", []):
            s = _template_single(sub)
            if s is not None:
                return s
    return None


def _post_processor_bos(pp) -> Optional[bool]:
    single = _template_single(pp)
    if single is None:
        return None
    return bool(single) and "SpecialToken" in single[0]


def _post_processor_bos_name(pp) -> Optional[str]:
    single = _template_single(pp) or []
    if single and "SpecialToken" in single[0]:
        return single[0]["SpecialToken"]["id"]
    return None


class StreamDecoder:
    """Incremental detokenization: ``feed(id)`` returns the newly complete text (UTF-8
    sequences split across tokens are held back until they are complete)."""

    def __init__(self, tok: Tokenizer, skip_special_tokens: bool = False):
        self.tok, self.skip = tok, skip_special_tokens
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def feed(self, tid: int) -> str:
        if self.skip and tid in self.tok.special_ids:
            return ""
        return self._dec.decode(self.tok.token_bytes(tid))

    def flush(self) -> str:
        return self._dec.decode(b"", final=True)


def load_tokenizer(model_path: str) -> Tokenizer:
    """From a HF model directory or a ``.gguf`` file."""
    if os.path.isfile(model_path) and model_path.lower().endswith(".gguf"):
        from ..quant.gguf import GgufFile

        with GgufFile(model_path) as g:
            return Tokenizer.from_gguf(g.metadata)
    return Tokenizer.from_dir(model_path)


def pretokenize(text: str, pattern: str) -> List[str]:
    """The pre-tokenizer pieces of ``text`` (for tests and debugging)."""
    rx = compile_pattern(pattern)
    out, pos = [], 0
    for m in rx.finditer(text):
        if m.start() > pos:
            out.append(text[pos:m.start()])
        if m.end() > m.start():
            out.append(m.group())
        pos = m.end()
    if pos < len(text):
        out.append(text[pos:])
    return out


def train_bpe(corpus: Sequence[str], n_merges: int, pattern: str = PAT_QWEN2) -> List[Tuple[str, str]]:
    """Tiny deterministic BPE trainer (most frequent pair, ties by first occurrence). For
    test tokenizers only."""
    words: Dict[Tuple[str, ...], int] = {}
    for text in corpus:
        for piece in pretokenize(text, pattern):
            w = tuple(BYTE_ENC[b] for b in piece.encode("utf-8"))
            words[w] = words.get(w, 0) + 1
    merges: List[Tuple[str, str]] = []
    for _ in range(n_merges):
        counts: Dict[Tuple[str, str], int] = {}
        for w, c in words.items():
            for a, b in zip(w, w[1:]):
                counts[(a, b)] = counts.get((a, b), 0) + c
        if not counts:
            break
        best = max(counts.items(), key=lambda kv: kv[1])[0]
        merges.append(best)
        nw: Dict[Tuple[str, ...], int] = {}
        for w, c in words.items():
            out, i = [], 0
            while i < len(w):
                if i < len(w) - 1 and (w[i], w[i + 1]) == best:
                    out.append(w[i] + w[i + 1])
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            nw[tuple(out)] = nw.get(tuple(out), 0) + c
        words = nw
    return merges
