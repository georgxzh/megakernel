"""Tokenizer, chat formats and text-level generation (standard library only)."""

import os
import random
import sys
import unicodedata
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from megakernel.runtime import EmuDevice, EngineConfig, SamplingParams  # noqa: E402
from megakernel.text import tokenizer as T  # noqa: E402
from megakernel.text.chat import ChatError, ChatFormat, detect_format, fit_messages  # noqa: E402
from megakernel.text.generate import ContextError, TextEngine, _holdback, load_text_engine  # noqa: E402
from megakernel.text.tokenizer import AddedToken, Tokenizer, TokenizerError, load_tokenizer, pretokenize  # noqa: E402
from tests.tiny_models import (CORPUS, gguf_tokenizer_metadata, special_id, tokenizer_files,  # noqa: E402
                               write_chat_model, write_gguf_model)
from tests.tmpdir import project_tempdir  # noqa: E402


def byte_vocab():
    return {T.BYTE_ENC[b]: b for b in range(256)}


def mini(merges, extra=(), **kw):
    """A tokenizer with the 256 byte tokens, ``merges`` and their results."""
    v = byte_vocab()
    for a, b in merges:
        v.setdefault(a + b, len(v))
    for t in extra:
        v.setdefault(t, len(v))
    return Tokenizer(vocab=v, merges=list(merges), **kw)


# ----------------------------------------------------------------------------------------
class TestPreTokenizer(unittest.TestCase):
    """Expected pieces derived by hand from the regex semantics (backtracking, lookahead)."""

    def test_llama3_and_qwen2(self):
        s = "Hello world's 12345 !!!\n\n  x"
        self.assertEqual(pretokenize(s, T.PAT_LLAMA3),
                         ["Hello", " world", "'s", " ", "123", "45", " !!!\n\n", " ", " x"])
        self.assertEqual(pretokenize(s, T.PAT_QWEN2),
                         ["Hello", " world", "'s", " ", "1", "2", "3", "4", "5", " !!!\n\n", " ", " x"])
        # \r\n is taken by \s*[\r\n]+; a tab may lead a word ([^\r\n\p{L}\p{N}]?); (?i:) contractions
        self.assertEqual(pretokenize("don't\r\n\tX I'M", T.PAT_LLAMA3), ["don", "'t", "\r\n", "\tX", " I", "'M"])
        self.assertEqual(pretokenize("a\n\n\nb", T.PAT_QWEN2), ["a", "\n\n\n", "b"])
        self.assertEqual(pretokenize("x   \ny", T.PAT_LLAMA3), ["x", "   \n", "y"])

    def test_gpt2_and_unicode_classes(self):
        self.assertEqual(pretokenize("héllo ٣٤ x²  _a", T.PAT_GPT2), ["héllo", " ٣٤", " x", "²", " ", " _", "a"])
        self.assertEqual(pretokenize("I'M", T.PAT_GPT2), ["I", "'", "M"])  # no (?i) in GPT-2's pattern
        rx = T.compile_pattern(r"\p{L}+|\p{N}+|\s+")
        self.assertEqual(rx.fullmatch("日本語").group(), "日本語")
        self.assertEqual(rx.fullmatch("٣½Ⅻ").group(), "٣½Ⅻ")  # Nd, No, Nl
        self.assertIsNotNone(rx.fullmatch(" 　 "))  # White_Space
        self.assertIsNone(rx.fullmatch("\x1c"))  # Python's \s would match this; White_Space does not
        self.assertIsNone(rx.fullmatch("_"))
        self.assertIsNone(rx.fullmatch("́"))  # combining mark: neither L nor N
        with self.assertRaises(TokenizerError):
            T.translate_pattern(r"\p{Lu}")
        with self.assertRaises(TokenizerError):
            T.translate_pattern(r"\w+")

    def test_pieces_cover_the_text(self):
        rng = random.Random(1)
        alphabet = "aZé日 \t\n\r1٣'!_-😀́ "
        for _ in range(300):
            s = "".join(rng.choice(alphabet) for _ in range(rng.randrange(1, 30)))
            for pat in (T.PAT_LLAMA3, T.PAT_QWEN2, T.PAT_GPT2):
                self.assertEqual("".join(pretokenize(s, pat)), s)


class TestBpe(unittest.TestCase):
    def test_byte_map(self):
        self.assertEqual(len(set(T.BYTE_ENC.values())), 256)
        self.assertEqual(T.BYTE_ENC[ord("A")], "A")
        self.assertEqual(T.BYTE_ENC[ord(" ")], "Ġ")
        self.assertEqual(T.BYTE_ENC[ord("\n")], "Ċ")

    def test_merge_order_by_rank(self):
        t = mini([("a", "b"), ("ab", "c")])
        self.assertEqual([t.decode([i]) for i in t.encode("abc")], ["abc"])
        t = mini([("b", "c"), ("a", "b")])
        self.assertEqual([t.decode([i]) for i in t.encode("abc")], ["a", "bc"])
        t = mini([("a", "a")])
        self.assertEqual([t.decode([i]) for i in t.encode("aaa")], ["aa", "a"])
        self.assertEqual([t.decode([i]) for i in t.encode("aaaa")], ["aa", "aa"])

    def test_ignore_merges(self):
        t = mini([("a", "b")], extra=["abc"])
        self.assertEqual([t.decode([i]) for i in t.encode("abc")], ["ab", "c"])
        t = mini([("a", "b")], extra=["abc"], ignore_merges=True)
        self.assertEqual([t.decode([i]) for i in t.encode("abc")], ["abc"])

    def test_spaces_and_multibyte(self):
        t = mini([("Ġ", "w")])
        ids = t.encode("a w")
        self.assertEqual([t.decode([i]) for i in ids], ["a", " w"])
        ids = t.encode("é😀")
        self.assertEqual(len(ids), 6)  # 2 + 4 bytes
        self.assertEqual(t.decode(ids), "é😀")
        self.assertEqual(t.decode(ids[:1]), "�")  # partial UTF-8 is replaced, as HF does
        dec = t.stream_decoder()
        parts = [dec.feed(i) for i in ids] + [dec.flush()]
        self.assertEqual(parts, ["", "é", "", "", "", "😀", ""])

    def test_added_tokens(self):
        added = [AddedToken("<|im_start|>", 300), AddedToken("<|x|>", 301, lstrip=True, rstrip=True),
                 AddedToken("<think>", 302, special=False)]
        t = mini([], added=added, nfc=True)
        ids = t.encode("a<|im_start|>b")
        self.assertEqual(ids, [ord("a"), 300, ord("b")])
        self.assertEqual(t.encode("a  <|x|>  b"), [ord("a"), 301, ord("b")])
        self.assertEqual(t.encode("<think>"), [302])
        plain = t.encode("<|im_start|>", split_special=False)
        self.assertNotIn(300, plain)
        self.assertEqual(t.decode(plain), "<|im_start|>")
        self.assertEqual(t.decode([300, ord("b"), 302], skip_special_tokens=True), "b<think>")
        self.assertEqual(t.decode([300, ord("b")]), "<|im_start|>b")

    def test_nfc(self):
        q = mini([], nfc=True)
        n = mini([])
        self.assertEqual(q.encode("é"), q.encode("é"))
        self.assertNotEqual(n.encode("é"), n.encode("é"))

    def test_round_trip(self):
        rng = random.Random(7)
        for fam in ("qwen2", "llama"):
            t = Tokenizer.from_hf(*tokenizer_files(fam))
            for _ in range(200):
                s = "".join(rng.choice("The quick 日本 é́ 1234 \n\t!?😀<>|") for _ in range(rng.randrange(0, 40)))
                want = unicodedata.normalize("NFC", s) if fam == "qwen2" else s
                self.assertEqual(t.decode(t.encode(s)), want)
            for text in CORPUS:
                ids = t.encode(text)
                self.assertLess(len(ids), len(text.encode("utf-8")))  # the merges do something
                self.assertEqual(t.decode(ids), text)

    def test_hf_loading_details(self):
        tj, tc = tokenizer_files("llama")
        t = Tokenizer.from_hf(tj, tc)
        self.assertTrue(t.add_bos and t.ignore_merges)
        self.assertEqual(t.bos_id, special_id("llama", "<|begin_of_text|>"))
        self.assertEqual(t.encode("Hi", add_special_tokens=True)[0], t.bos_id)
        self.assertNotIn(t.bos_id, t.encode("Hi"))
        tj2 = dict(tj, model=dict(tj["model"], merges=[m.split(" ") for m in tj["model"]["merges"]]))
        self.assertEqual(Tokenizer.from_hf(tj2, tc).encode(CORPUS[0]), t.encode(CORPUS[0]))  # list-style merges
        q = Tokenizer.from_hf(*tokenizer_files("qwen3"))
        self.assertFalse(q.add_bos)
        self.assertEqual(q.eos_id, special_id("qwen3", "<|im_end|>"))
        for bad in (dict(tj, model=dict(tj["model"], type="Unigram")),
                    dict(tj, model=dict(tj["model"], byte_fallback=True)),
                    dict(tj, normalizer={"type": "NFKC"}),
                    dict(tj, pre_tokenizer={"type": "Whitespace"})):
            with self.assertRaises(TokenizerError):
                Tokenizer.from_hf(bad, tc)
        v = dict(tj["model"]["vocab"])
        del v[T.BYTE_ENC[0]]
        with self.assertRaises(TokenizerError):
            Tokenizer.from_hf(dict(tj, model=dict(tj["model"], vocab=v, merges=[])), tc)

    def test_gguf_tokenizer_matches_hf(self):
        rng = random.Random(3)
        for fam in ("qwen2", "qwen3", "llama"):
            hf = Tokenizer.from_hf(*tokenizer_files(fam))
            g = Tokenizer.from_gguf(gguf_tokenizer_metadata(fam))
            self.assertEqual((g.bos_id, g.eos_id, g.add_bos, g.nfc, g.ignore_merges),
                             (hf.bos_id, hf.eos_id, hf.add_bos, hf.nfc, hf.ignore_merges))
            specials = [a.content for a in hf.added]
            for _ in range(100):
                s = "".join(rng.choice(CORPUS[rng.randrange(4)].split(" ") + specials) + rng.choice(" \n")
                            for _ in range(rng.randrange(1, 12)))
                self.assertEqual(g.encode(s, add_special_tokens=True), hf.encode(s, add_special_tokens=True))
        with self.assertRaises(TokenizerError):
            Tokenizer.from_gguf(dict(gguf_tokenizer_metadata("qwen2"), **{"tokenizer.ggml.model": "llama"}))
        with self.assertRaises(TokenizerError):
            Tokenizer.from_gguf(dict(gguf_tokenizer_metadata("qwen2"), **{"tokenizer.ggml.pre": "deepseek-llm"}))

    def test_load_from_files(self):
        with project_tempdir() as d:
            p = os.path.join(d, "m")
            write_chat_model(p, "qwen2")
            t = load_tokenizer(p)
            self.assertIn("You are Qwen", t.chat_template)
            gp = os.path.join(d, "m.gguf")
            write_gguf_model(gp, "llama", mtype="F16", extra_metadata=gguf_tokenizer_metadata("llama"), vocab_size=320)
            g = load_tokenizer(gp)
            self.assertEqual(g.encode(CORPUS[1]), Tokenizer.from_hf(*tokenizer_files("llama")).encode(CORPUS[1]))
            with self.assertRaises(TokenizerError):
                load_tokenizer(d)


# ----------------------------------------------------------------------------------------
class TestChatFormats(unittest.TestCase):
    def test_detect(self):
        _, tc = tokenizer_files("qwen2")
        f = detect_format(tc["chat_template"])
        self.assertEqual((f.name, f.default_system), ("chatml", "You are Qwen, created by Alibaba Cloud. You are a "
                                                                "helpful assistant."))
        self.assertEqual(detect_format(tokenizer_files("qwen3")[1]["chat_template"]).name, "qwen3")
        f = detect_format(tokenizer_files("llama")[1]["chat_template"], "<|begin_of_text|>")
        self.assertEqual((f.name, f.end_of_turn), ("llama3", "<|eot_id|>"))
        self.assertEqual(detect_format("{{ '<|start_header_id|>' }}").name, "llama3-plain")
        self.assertEqual(detect_format("{{ '<|im_start|>' }}").default_system, None)
        self.assertIsNone(detect_format(None))
        self.assertEqual(detect_format("{{ messages }}").name, "jinja")

    def test_chatml(self):
        f = ChatFormat("chatml", default_system="SYS")
        u = [{"role": "user", "content": "hi"}]
        self.assertEqual(f.render(u), "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
                                      "<|im_start|>assistant\n")
        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"}, {"role": "tool", "content": "r1"},
                {"role": "tool", "content": "r2"}, {"role": "user", "content": [{"type": "text", "text": "c"}]}]
        self.assertEqual(f.render(msgs, add_generation_prompt=False),
                         "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\nb"
                         "<|im_end|>\n<|im_start|>user\n<tool_response>\nr1\n</tool_response>\n<tool_response>\nr2\n"
                         "</tool_response><|im_end|>\n<|im_start|>user\nc<|im_end|>\n")

    def test_qwen3(self):
        f = ChatFormat("qwen3")
        msgs = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "<think>\nr1\n</think>\n\na1"},
                {"role": "user", "content": "q2"}]
        self.assertEqual(f.render(msgs), "<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\na1<|im_end|>\n"
                                         "<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n")
        self.assertTrue(f.render(msgs, enable_thinking=False).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        # an assistant turn after the last user query keeps its reasoning
        m2 = msgs + [{"role": "assistant", "content": "a2", "reasoning_content": "r2"}]
        self.assertTrue(f.render(m2, add_generation_prompt=False).endswith(
            "<|im_start|>assistant\n<think>\nr2\n</think>\n\na2<|im_end|>\n"))
        m3 = [{"role": "system", "content": "S"}] + msgs
        self.assertTrue(f.render(m3).startswith("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nq1"))

    def test_llama3(self):
        f = ChatFormat("llama3", bos_token="<|begin_of_text|>")
        msgs = [{"role": "system", "content": " Be brief. "}, {"role": "user", "content": " hi \n"},
                {"role": "assistant", "content": "yo"}]
        self.assertEqual(f.render(msgs, date_string="12 Dec 2026"),
                         "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: "
                         "December 2023\nToday Date: 12 Dec 2026\n\nBe brief.<|eot_id|><|start_header_id|>user"
                         "<|end_header_id|>\n\nhi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nyo"
                         "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
        p = ChatFormat("llama3-plain", bos_token="<B>")
        self.assertEqual(p.render([{"role": "user", "content": "x"}], add_generation_prompt=False),
                         "<B><|start_header_id|>user<|end_header_id|>\n\nx<|eot_id|>")

    def test_errors_and_fitting(self):
        f = ChatFormat("chatml")
        for bad in ([{"role": "robot", "content": "x"}], [{"role": "user", "content": 3}],
                    [{"role": "user", "content": [{"type": "image_url"}]}],
                    [{"role": "assistant", "content": "", "tool_calls": [{}]}], []):
            with self.assertRaises(ChatError):
                f.render(bad)
        try:
            import jinja2  # noqa: F401
        except ImportError:
            with self.assertRaises(ChatError):
                ChatFormat("jinja", template="{{ x }}").render([{"role": "user", "content": "x"}])
        msgs = [{"role": "system", "content": "S"}] + [{"role": r, "content": str(i)}
                                                       for i, r in enumerate(["user", "assistant"] * 3)]
        count = lambda m: 10 * len(m)  # noqa: E731
        fitted = fit_messages(msgs, count, 35)
        self.assertEqual([m["content"] for m in fitted], ["S", "4", "5"])
        self.assertEqual(fitted[1]["role"], "user")
        with self.assertRaises(ChatError):
            fit_messages(msgs, count, 15)


# ----------------------------------------------------------------------------------------
class TestTextGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = project_tempdir()
        cls.path = os.path.join(cls.tmp.name, "q3")
        write_chat_model(cls.path, "qwen3", seed=4)
        cls.te = load_text_engine(cls.path, EmuDevice(max_workers=4),
                                  EngineConfig(max_ctx=96, max_inflight=1, schedule=dict(row_align=8)))
        cls.prompt = cls.te.chat_prompt([{"role": "user", "content": "Hello world!"}])

    @classmethod
    def tearDownClass(cls):
        cls.te.engine.close()
        cls.tmp.cleanup()

    def greedy(self, n=12, **kw):
        return self.te.complete(self.prompt, n, SamplingParams(greedy=True), **kw)

    def test_holdback(self):
        self.assertEqual(_holdback("abc", ["cde"]), 1)
        self.assertEqual(_holdback("abcd", ["cde", "bcdx"]), 3)
        self.assertEqual(_holdback("abc", ["xyz"]), 0)
        self.assertEqual(_holdback("xa", ["ab"]), 1)
        self.assertEqual(_holdback("ab", ["ab"]), 0)  # a full match is found by the search, not held back

    def test_stream_equals_complete_and_finish_reasons(self):
        c = self.greedy()
        self.assertEqual((c.finish_reason, c.completion_tokens, c.prompt_tokens), ("length", 12, len(self.prompt)))
        chunks = list(self.te.stream(self.prompt, 12, SamplingParams(greedy=True)))
        self.assertEqual("".join(ch.text for ch in chunks), c.text)
        self.assertEqual([ch.finish_reason for ch in chunks][-1], "length")
        self.assertTrue(all(ch.finish_reason is None for ch in chunks[:-1]))
        self.assertEqual(self.te.last.cached_tokens, len(self.prompt) - 1)  # prefix reuse across requests
        self.assertEqual(c.text, self.te.tok.decode(c.tokens, skip_special_tokens=True))

    def test_stop_strings(self):
        full = self.greedy(16).text
        for k in (3, len(full) // 2):
            stop = full[k:k + 3]
            want = full[:full.find(stop)]
            c = self.greedy(16, stop=[stop, "\x00never"])
            self.assertEqual((c.text, c.finish_reason), (want, "stop"))
            streamed = "".join(ch.text for ch in self.te.stream(self.prompt, 16, SamplingParams(greedy=True),
                                                                 stop=[stop]))
            self.assertEqual(streamed, want)

    def test_stop_tokens(self):
        c = self.greedy(8)
        stop_tok = c.tokens[3]
        first = c.tokens.index(stop_tok)
        s = self.greedy(8, stop_ids=[stop_tok])
        self.assertEqual((s.finish_reason, s.tokens), ("stop", c.tokens[:first + 1]))
        self.assertEqual(s.text, self.te.tok.decode(c.tokens[:first], skip_special_tokens=True))
        ids = self.te.default_stop_ids()
        self.assertIn(special_id("qwen3", "<|im_end|>"), ids)
        self.assertIn(special_id("qwen3", "<|endoftext|>"), ids)

    def test_context_limits(self):
        with self.assertRaises(ContextError):
            self.te.complete(list(range(96)), 4)
        c = self.te.complete(list(range(90)), 20, SamplingParams(greedy=True), stop_ids=[])
        self.assertEqual((c.completion_tokens, c.finish_reason), (7, "length"))  # positions 89..95
        self.assertEqual(self.te.engine.kv_len, 96)
        msgs = [{"role": "user", "content": "The quick brown fox jumps over the lazy dog. " * 3}] * 5
        fitted = self.te.fit_chat(msgs, reserve=16)
        self.assertLess(len(fitted), 5)
        self.assertLessEqual(len(self.te.chat_prompt(fitted)), 96 - 16)

    def test_raw_model_without_template(self):
        with project_tempdir() as d:
            p = os.path.join(d, "m")
            write_chat_model(p, "llama", seed=1, hidden_size=64, head_dim=16)
            os.remove(os.path.join(p, "tokenizer_config.json"))
            tok = load_tokenizer(p)
            with self.assertRaises(ValueError):  # the tokenizer must fit the model's vocabulary
                stub = SimpleNamespace(mc=SimpleNamespace(dims=SimpleNamespace(vocab=320)))
                TextEngine(stub, Tokenizer(vocab=byte_vocab(), merges=[], added=[AddedToken("<x>", 999)]))
            te = load_text_engine(p, EmuDevice(max_workers=2), EngineConfig(max_ctx=32, schedule=dict(row_align=8)))
            try:
                self.assertIsNone(te.chat_format)
                with self.assertRaises(ContextError):
                    te.chat_prompt([{"role": "user", "content": "x"}])
                ids = te.text_prompt("Hello")
                self.assertEqual(ids[0], tok.bos_id)  # no template, but the post-processor adds BOS
                self.assertEqual(te.complete(ids, 3, SamplingParams(greedy=True)).completion_tokens, 3)
            finally:
                te.engine.close()


if __name__ == "__main__":
    unittest.main()
