"""OpenAI-compatible server (through its socket-free request handler), CLI, and long-context
decoding on the emulator (standard library only).

The real-socket test runs only with MK_SOCKET_TESTS=1 (it binds 127.0.0.1 on a free port)."""

import io
import json
import math
import os
import random
import struct
import sys
import threading
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from megakernel.cli import main as cli_main  # noqa: E402
from megakernel.hf import Checkpoint, load_config  # noqa: E402
from megakernel.hf.config import parse_config, rope_attention_factor, rope_inv_freq  # noqa: E402
from megakernel.quant import gguf  # noqa: E402
from megakernel.reference import PyReference  # noqa: E402
from megakernel.runtime import EmuDevice, Engine, EngineConfig, SamplingParams  # noqa: E402
from megakernel.server import OpenAIApp  # noqa: E402
from megakernel.text.generate import load_text_engine  # noqa: E402
from tests.tiny_models import CONFIGS, gguf_tokenizer_metadata, write_chat_model, write_gguf_model, write_model  # noqa: E402
from tests.tmpdir import project_tempdir  # noqa: E402


def h16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def rel_err(got, want):
    return max(abs(a - b) for a, b in zip(got, want)) / max(abs(x) for x in want)


def sse_events(body_iter):
    raw = b"".join(body_iter).decode("utf-8")
    events = [e[len("data: "):] for e in raw.split("\n\n") if e]
    assert events[-1] == "[DONE]", events[-1]
    return [json.loads(e) for e in events[:-1]]


class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = project_tempdir()
        p = os.path.join(cls.tmp.name, "q2")
        write_chat_model(p, "qwen2", seed=5)
        cls.te = load_text_engine(p, EmuDevice(max_workers=4),
                                  EngineConfig(max_ctx=128, max_inflight=2, schedule=dict(row_align=8)))
        cls.logs = []
        cls.app = OpenAIApp(cls.te, "tiny", default_max_tokens=10, log=cls.logs.append)
        cls.keyed = OpenAIApp(cls.te, "tiny", api_key="sk-test", log=cls.logs.append)

    @classmethod
    def tearDownClass(cls):
        cls.te.engine.close()
        cls.tmp.cleanup()

    def post(self, path, obj, app=None, headers=None):
        body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        return (app or self.app).handle("POST", path, headers or {}, body)

    def jpost(self, path, obj, status=200, **kw):
        r = self.post(path, obj, **kw)
        self.assertFalse(r.streaming)
        data = json.loads(r.body)
        self.assertEqual(r.status, status, data)
        return data

    CHAT = {"model": "tiny", "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "temperature": 0, "max_tokens": 12}

    def test_basic_endpoints(self):
        r = self.app.handle("GET", "/health", {}, b"")
        self.assertEqual((r.status, json.loads(r.body)), (200, {"status": "ok"}))
        models = json.loads(self.app.handle("GET", "/v1/models", {}, b"").body)
        self.assertEqual(models["data"][0]["id"], "tiny")
        self.assertEqual(models["data"][0]["max_model_len"], 128)
        self.assertEqual(self.app.handle("GET", "/v1/nope", {}, b"").status, 404)
        self.assertEqual(self.app.handle("GET", "/v1/chat/completions", {}, b"").status, 405)
        self.assertEqual(self.post("/v1/chat/completions", b"{not json").status, 400)
        self.assertEqual(self.post("/v1/chat/completions", b"[1]").status, 400)

    def test_auth(self):
        self.assertEqual(self.keyed.handle("GET", "/v1/models", {}, b"").status, 401)
        self.assertEqual(self.keyed.handle("GET", "/v1/models", {"Authorization": "Bearer nope"}, b"").status, 401)
        self.assertEqual(self.keyed.handle("GET", "/v1/models", {"authorization": "Bearer sk-test"}, b"").status, 200)
        self.assertEqual(self.keyed.handle("GET", "/health", {}, b"").status, 200)

    def test_chat_completion(self):
        d = self.jpost("/v1/chat/completions", self.CHAT)
        self.assertEqual(d["object"], "chat.completion")
        self.assertTrue(d["id"].startswith("chatcmpl-"))
        ch = d["choices"][0]
        self.assertEqual((ch["message"]["role"], ch["finish_reason"]), ("assistant", "length"))
        want_prompt = self.te.chat_prompt(self.CHAT["messages"])
        self.assertEqual(d["usage"]["prompt_tokens"], len(want_prompt))
        self.assertEqual(d["usage"]["completion_tokens"], 12)
        self.assertEqual(d["usage"]["total_tokens"], len(want_prompt) + 12)
        direct = self.te.complete(want_prompt, 12, SamplingParams(greedy=True))
        self.assertEqual(ch["message"]["content"], direct.text)
        again = self.jpost("/v1/chat/completions", self.CHAT)
        self.assertEqual(again["choices"][0]["message"]["content"], direct.text)
        self.assertEqual(again["usage"]["prompt_tokens_details"]["cached_tokens"], len(want_prompt) - 1)

    def test_streaming(self):
        full = self.jpost("/v1/chat/completions", self.CHAT)["choices"][0]["message"]["content"]
        r = self.post("/v1/chat/completions", dict(self.CHAT, stream=True, stream_options={"include_usage": True}))
        self.assertTrue(r.streaming)
        self.assertIn(("Content-Type", "text/event-stream"), r.headers)
        ev = sse_events(r.body)
        self.assertEqual(ev[0]["choices"][0]["delta"], {"role": "assistant", "content": ""})
        self.assertTrue(all(e["object"] == "chat.completion.chunk" for e in ev))
        text = "".join(e["choices"][0]["delta"].get("content", "") for e in ev if e["choices"])
        self.assertEqual(text, full)
        fin = [e for e in ev if e["choices"] and e["choices"][0]["finish_reason"]]
        self.assertEqual([e["choices"][0]["finish_reason"] for e in fin], ["length"])
        self.assertEqual(ev[-1]["choices"], [])
        self.assertEqual(ev[-1]["usage"]["completion_tokens"], 12)

    def test_stop_strings(self):
        full = self.jpost("/v1/chat/completions", self.CHAT)["choices"][0]["message"]["content"]
        stop = full[4:6]
        want = full[:full.find(stop)]
        d = self.jpost("/v1/chat/completions", dict(self.CHAT, stop=stop))
        self.assertEqual((d["choices"][0]["message"]["content"], d["choices"][0]["finish_reason"]), (want, "stop"))
        ev = sse_events(self.post("/v1/chat/completions", dict(self.CHAT, stop=[stop], stream=True)).body)
        self.assertEqual("".join(e["choices"][0]["delta"].get("content", "") for e in ev), want)
        self.assertEqual(ev[-1]["choices"][0]["finish_reason"], "stop")

    def test_completions(self):
        d = self.jpost("/v1/completions", {"prompt": "The quick brown", "max_tokens": 5, "temperature": 0})
        self.assertEqual((d["object"], d["choices"][0]["finish_reason"]), ("text_completion", "length"))
        ids = self.te.text_prompt("The quick brown")
        d2 = self.jpost("/v1/completions", {"prompt": ids, "max_tokens": 5, "temperature": 0})
        self.assertEqual(d2["choices"][0]["text"], d["choices"][0]["text"])
        d3 = self.jpost("/v1/completions", {"prompt": ["The quick brown"], "max_tokens": 5, "temperature": 0})
        self.assertEqual(d3["choices"][0]["text"], d["choices"][0]["text"])
        ev = sse_events(self.post("/v1/completions", {"prompt": ids, "max_tokens": 5, "temperature": 0,
                                                      "stream": True}).body)
        self.assertEqual("".join(e["choices"][0]["text"] for e in ev), d["choices"][0]["text"])
        self.assertEqual(d["usage"]["prompt_tokens"], len(ids))

    def test_sampling_is_seeded(self):
        req = dict(self.CHAT, temperature=0.9, top_p=0.95, top_k=20, seed=1234)
        a = self.jpost("/v1/chat/completions", req)["choices"][0]["message"]["content"]
        b = self.jpost("/v1/chat/completions", req)["choices"][0]["message"]["content"]
        self.assertEqual(a, b)

    def test_rejected_requests(self):
        bad = [dict(n=2), dict(logprobs=True), dict(logit_bias={"1": 5}), dict(tools=[{"type": "function"}]),
               dict(temperature=3), dict(top_p=0), dict(max_tokens=0), dict(seed="x"), dict(stop=["a"] * 5),
               dict(messages=[]), dict(messages=[{"role": "robot", "content": "x"}]),
               dict(response_format={"type": "json_object"}), dict(temperature="hot")]
        for b in bad:
            with self.subTest(b=b):
                d = self.jpost("/v1/chat/completions", dict(self.CHAT, **b), status=400)
                self.assertIn("message", d["error"])
        long = {"role": "user", "content": "The quick brown fox jumps over the lazy dog. " * 20}
        d = self.jpost("/v1/chat/completions", dict(self.CHAT, messages=[long]), status=400)
        self.assertEqual(d["error"]["code"], "context_length_exceeded")
        self.jpost("/v1/completions", {"prompt": [999999]}, status=400)
        self.jpost("/v1/completions", {"prompt": {"x": 1}}, status=400)
        self.jpost("/v1/completions", {"prompt": "x", "echo": True}, status=400)

    def test_ignored_penalties_are_logged(self):
        self.logs.clear()
        self.jpost("/v1/chat/completions", dict(self.CHAT, presence_penalty=0.5, max_tokens=2))
        self.assertTrue(any("presence_penalty" in m for m in self.logs))
        d = self.jpost("/v1/chat/completions", dict(self.CHAT, top_k=500, max_tokens=2))
        self.assertEqual(d["choices"][0]["finish_reason"], "length")

    def test_client_disconnect_releases_the_engine(self):
        r = self.post("/v1/chat/completions", dict(self.CHAT, stream=True, max_tokens=20))
        it = iter(r.body)
        next(it)
        next(it)
        self.assertTrue(self.app.lock.locked())
        it.close()  # what the HTTP adapter does when the socket breaks
        self.assertFalse(self.app.lock.locked())
        n = self.te.engine.kv_len
        self.assertLess(n, len(self.te.chat_prompt(self.CHAT["messages"])) + 20)
        d = self.jpost("/v1/chat/completions", self.CHAT)
        self.assertEqual(d["choices"][0]["finish_reason"], "length")

    def test_requests_are_serialized(self):
        results = []

        def worker(i):
            d = json.loads(self.post("/v1/chat/completions", dict(self.CHAT, max_tokens=4 + i)).body)
            results.append(d["usage"]["completion_tokens"])

        ts = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(sorted(results), [4, 5, 6])

    @unittest.skipUnless(os.environ.get("MK_SOCKET_TESTS") == "1", "set MK_SOCKET_TESTS=1 to bind 127.0.0.1")
    def test_over_http(self):  # not run by default
        import urllib.request
        from megakernel.server import make_server

        srv = make_server(self.app, "127.0.0.1", 0)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"
            req = urllib.request.Request(url, json.dumps(self.CHAT).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                d = json.loads(resp.read())
            self.assertEqual(d["choices"][0]["finish_reason"], "length")
            req = urllib.request.Request(url, json.dumps(dict(self.CHAT, stream=True)).encode())
            with urllib.request.urlopen(req, timeout=60) as resp:
                self.assertIn(b"[DONE]", resp.read())
        finally:
            srv.shutdown()
            srv.server_close()


# ----------------------------------------------------------------------------------------
class TestCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = project_tempdir()
        cls.path = os.path.join(cls.tmp.name, "q3")
        write_chat_model(cls.path, "qwen3", seed=3)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_cli(self, argv, stdin=""):
        out, err = io.StringIO(), io.StringIO()
        code = cli_main(argv, stdin=io.StringIO(stdin), stdout=out, stderr=err)
        return code, out.getvalue(), err.getvalue()

    EMU = ["--device", "emu", "--workers", "4", "--max-ctx", "128"]

    def test_info_and_tokenize(self):
        code, out, _ = self.run_cli(["info", self.path, "--quant", "int4-lm8", "--max-ctx", "4096"])
        self.assertEqual(code, 0)
        self.assertIn("int4", out)
        self.assertIn("kv cache", out)
        code, out, _ = self.run_cli(["tokenize", self.path, "Hello <|im_end|>"])
        self.assertEqual(code, 0)
        self.assertIn("'<|im_end|>'", out)
        code, out, _ = self.run_cli(["tokenize", self.path, "Hello <|im_end|>", "--no-special"])
        self.assertNotIn("'<|im_end|>'", out)

    def test_generate(self):
        code, out, err = self.run_cli(["generate", self.path, "-p", "Hello", "--greedy", "--max-tokens", "6"] + self.EMU)
        self.assertEqual(code, 0, err)
        self.assertIn("6 generated", err)
        self.assertIn("measured on device 'emu'", err)
        te = load_text_engine(self.path, EmuDevice(max_workers=4), EngineConfig(max_ctx=128))
        try:
            want = te.complete(te.chat_prompt([{"role": "user", "content": "Hello"}]), 6,
                               SamplingParams(greedy=True)).text
        finally:
            te.engine.close()
        self.assertEqual(out, want + "\n")
        code, out2, _ = self.run_cli(["generate", self.path, "-p", "Hello", "--greedy", "--max-tokens", "6",
                                      "--raw"] + self.EMU)
        self.assertEqual(code, 0)

    def test_chat_repl(self):
        script = "Hi there\n/think off\nAnd now?\n/system Be terse.\nOk\n/bogus\n/exit\n"
        code, out, err = self.run_cli(["chat", self.path, "--greedy", "--max-tokens", "4"] + self.EMU, script)
        self.assertEqual(code, 0, err)
        self.assertEqual(err.count("4 tokens"), 3)
        self.assertIn("[thinking off]", err)
        self.assertIn("history cleared", err)
        self.assertIn("unknown command /bogus", err)
        self.assertRegex(err, r"[1-9]\d* prompt tokens reused")  # the second turn reuses the first's KV

    def test_errors(self):
        code, _, err = self.run_cli(["info", os.path.join(self.tmp.name, "missing")])
        self.assertEqual(code, 1)
        self.assertIn("error:", err)

    def test_gguf_model(self):
        with project_tempdir() as d:
            gp = os.path.join(d, "m.gguf")
            write_gguf_model(gp, "qwen3", seed=3, mtype="Q8_0", extra_metadata=gguf_tokenizer_metadata("qwen3"),
                             vocab_size=320, eos_token_id=[317, 316])
            code, out, err = self.run_cli(["generate", gp, "-p", "Hello", "--greedy", "--max-tokens", "3"] + self.EMU)
            self.assertEqual(code, 0, err)
            self.assertIn("3 generated", err)
            code, out, _ = self.run_cli(["info", gp])
            self.assertIn("int8", out)


# ----------------------------------------------------------------------------------------
class TestLongContext(unittest.TestCase):
    """Decode at position ~9000: the same random KV cache is injected into the engine (fp16
    rows in device memory) and the reference, then the next tokens' logits are compared."""

    P, T = 9000, 9216

    def run_at(self, family, **overrides):
        with project_tempdir() as dd:
            p = os.path.join(dd, family)
            write_model(p, family, seed=2, **overrides)
            mc = load_config(p)
            m = mc.dims
            with Checkpoint.open(p) as ck:
                eng = Engine(mc, ck, EmuDevice(max_workers=8),
                             EngineConfig(max_ctx=self.T, max_inflight=1, schedule=dict(row_align=8)))
                ref = PyReference(mc, ck)
        rng = random.Random(5)
        L, G, d, P, T = m.n_layers, m.n_kv_heads, m.head_dim, self.P, self.T
        kc = [[[[h16(rng.gauss(0, 1.5)) for _ in range(d)] for _ in range(P)] for _ in range(G)] for _ in range(L)]
        vc = [[[[h16(rng.gauss(0, 1)) for _ in range(d)] for _ in range(P)] for _ in range(G)] for _ in range(L)]
        for l in range(L):
            for g in range(G):
                off = (l * G + g) * T * d * 2
                eng.dev.upload(eng.buf["k_cache"] + off, struct.pack(f"<{P * d}e", *[x for r in kc[l][g] for x in r]))
                eng.dev.upload(eng.buf["v_cache"] + off, struct.pack(f"<{P * d}e", *[x for r in vc[l][g] for x in r]))
        toks = [rng.randrange(m.vocab) for _ in range(P)]
        eng._tokens, eng._kv_len = list(toks), P  # as if the prompt had been prefilled
        ref.k_cache = [[list(kc[l][g]) for g in range(G)] for l in range(L)]
        ref.v_cache = [[list(vc[l][g]) for g in range(G)] for l in range(L)]
        ref.pos = P
        lg = ref.step(11)
        errs = []
        for tok in eng.generate(toks + [11], 2, SamplingParams(greedy=True), stop_ids=[]):
            errs.append(rel_err(eng.read_logits(), lg))
            lg = ref.step(tok)
        self.assertEqual(eng.stats["cached_tokens"], P)
        self.assertEqual(eng.kv_len, P + 2)
        # sensitivity: the reference without the oldest half of the cache is far off
        ref.k_cache = [[r[: P // 2] for r in kc[l]] for l in range(L)]
        ref.v_cache = [[r[: P // 2] for r in vc[l]] for l in range(L)]
        ref.pos = P + 1
        trunc = rel_err(eng.read_logits(), ref.step(eng.tokens[-2]))
        eng.close()
        return errs, trunc

    def test_qwen2_yarn_at_9000(self):
        errs, trunc = self.run_at("qwen2", max_position_embeddings=32768,
                                  rope_scaling=dict(rope_type="yarn", factor=4.0, original_max_position_embeddings=4096))
        self.assertLess(max(errs), 5e-3)
        self.assertGreater(trunc, 4 * max(errs))

    def test_llama3_scaling_at_9000(self):
        errs, trunc = self.run_at("llama", max_position_embeddings=16384)
        self.assertLess(max(errs), 5e-3)
        self.assertGreater(trunc, 4 * max(errs))


class TestRopeScaling(unittest.TestCase):
    def test_yarn_by_hand(self):
        # d = 16, theta 1e6, factor 4, original 4096 -> correction range [1, 4] (floor 1.745, ceil 3.75)
        sc = dict(rope_type="yarn", factor=4.0, original_max_position_embeddings=4096)
        base = rope_inv_freq(16, 1e6)
        y = rope_inv_freq(16, 1e6, sc)
        f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]  # noqa: E731
        self.assertEqual(y[0], base[0])
        self.assertEqual(y[1], base[1])
        b2 = 1.0 / (1e6 ** (4 / 16))
        self.assertEqual(y[2], f32(b2 / 4 * (1 / 3) + b2 * (2 / 3)))
        for i in range(4, 8):
            self.assertEqual(y[i], f32((1.0 / (1e6 ** (2 * i / 16))) / 4))
        self.assertAlmostEqual(rope_attention_factor(sc), 0.1 * math.log(4) + 1)
        self.assertEqual(rope_attention_factor(dict(sc, attention_factor=1.5)), 1.5)
        self.assertEqual(rope_attention_factor(None), 1.0)
        cfg = dict(CONFIGS["qwen2"], rope_scaling=sc)
        mc = parse_config(cfg)
        self.assertAlmostEqual(mc.attn_scale, (0.1 * math.log(4) + 1) ** 2 / 4)
        lin = rope_inv_freq(16, 1e6, dict(type="linear", factor=2.0))
        self.assertEqual(lin, [f32(b / 2) for b in rope_inv_freq(16, 1e6)])
        from megakernel.hf.config import UnsupportedModel
        with self.assertRaises(UnsupportedModel):
            parse_config(dict(CONFIGS["qwen2"], rope_scaling=dict(rope_type="dynamic", factor=2.0)))

    def test_gguf_yarn_metadata(self):
        with project_tempdir() as d:
            gp = os.path.join(d, "y.gguf")
            md = {"qwen2.rope.scaling.type": "yarn", "qwen2.rope.scaling.factor": 4.0,
                  "qwen2.rope.scaling.original_context_length": 4096}
            write_gguf_model(gp, "qwen2", mtype="F16", extra_metadata=md)
            mc, src = gguf.open_gguf(gp)
            src.close()
            self.assertEqual(mc.rope_scaling, {"rope_type": "yarn", "factor": 4.0,
                                               "original_max_position_embeddings": 4096})


if __name__ == "__main__":
    unittest.main()
