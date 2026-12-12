"""Command line: ``python -m megakernel <command> MODEL ...``

Commands:

| Command | What it does | Needs a GPU |
|---|---|---|
| `info` | model, weight formats, schedule and memory plan | no |
| `tokenize` | token ids and pieces of a text | no |
| `generate` | one completion (chat-formatted unless `--raw`), streamed to stdout | yes (or `--device emu`) |
| `chat` | interactive multi-turn chat; `/reset`, `/system TEXT`, `/think on|off`, `/exit` | yes (or `--device emu`) |
| `serve` | OpenAI-compatible HTTP server (default `127.0.0.1:8000`) | yes (or `--device emu`) |

MODEL is a Hugging Face directory (config.json, safetensors, tokenizer.json) or a .gguf
file. `--device emu` runs the functional emulator: it is only usable for the tiny test
models, being many orders of magnitude slower than a GPU.

The GPU path is UNTESTED (see STATUS.md); the tokens/s numbers printed by `generate` are
measurements of whatever device ran, not claims.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Optional, Sequence, TextIO

QUANT_CHOICES = ("fp16", "int8", "int4", "int4-lm8", "source")


def _quant(name: str, is_gguf: bool):
    from .quant.formats import QuantConfig

    if name == "auto":
        name = "source" if is_gguf else "fp16"
    if name == "fp16":
        return None
    if name == "source":
        return QuantConfig.source()
    if name == "int4-lm8":
        return QuantConfig.uniform("int4", lm_head="int8")
    return QuantConfig.uniform(name)


def _is_gguf(path: str) -> bool:
    return os.path.isfile(path) and path.lower().endswith(".gguf")


def _open_source(path: str):
    """(ModelConfig, TensorSource) without a device."""
    if _is_gguf(path):
        from .quant.gguf import open_gguf

        return open_gguf(path)
    from .hf.config import load_config
    from .hf.safetensors import Checkpoint

    return load_config(path), Checkpoint.open(path)


def _device(args):
    if args.device == "emu":
        from .runtime.emulator import EmuDevice

        return EmuDevice(max_workers=args.workers or 8)
    from .runtime.hip import HipDevice

    return HipDevice(args.gpu)


def _engine_config(args):
    from .runtime.engine import EngineConfig

    return EngineConfig(max_ctx=args.max_ctx, num_workers=args.workers, quant=_quant(args.quant, _is_gguf(args.model)),
                        gpu=args.gpu_spec)


def _text_engine(args):
    from .text.generate import load_text_engine

    return load_text_engine(args.model, _device(args), _engine_config(args), tokenizer_path=args.tokenizer)


def _sampling(args):
    from .runtime.engine import SamplingParams

    return SamplingParams(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, seed=args.seed,
                          greedy=args.greedy or args.temperature == 0.0)


# ---- commands ------------------------------------------------------------------------
def cmd_info(args, out: TextIO) -> int:
    from .runtime.program import build_programs
    from .runtime.weights import WeightPlan
    from .sched import CostModel, ScheduleConfig

    mc, src = _open_source(args.model)
    try:
        q = _quant(args.quant, _is_gguf(args.model))
        plan = WeightPlan(mc, src, quant=q)
        m = mc.dims
        W = args.workers or 96
        over = {"k_align": 32} if plan.quantized else {}
        cfg = ScheduleConfig(W, **over)
        cost = CostModel.default(W, gpu=args.gpu_spec, fmt=q.dominant if q and plan.quantized else "fp16")
        decode, prefill, rcfg = build_programs(m, cfg, cost)
        kv = 2 * m.n_layers * m.n_kv_heads * args.max_ctx * m.head_dim * 2
        print(f"model        {mc.family}: {m.n_layers} layers, hidden {m.hidden}, heads {m.n_heads}/{m.n_kv_heads} "
              f"(head_dim {m.head_dim}), intermediate {m.intermediate}, vocab {m.vocab}", file=out)
        print(f"rope         theta {mc.rope_theta:g}, scaling {mc.rope_scaling.get('rope_type', mc.rope_scaling.get('type')) if mc.rope_scaling else 'none'}"
              f", max_position_embeddings {mc.max_position_embeddings}", file=out)
        fmts = sorted({plan.format_name(k) for k in plan.formats})
        print(f"weights      {plan.total_bytes / 2**20:.1f} MiB ({', '.join(fmts) or 'fp16'})", file=out)
        for n in plan.notes:
            print(f"             note: {n}", file=out)
        print(f"kv cache     {kv / 2**20:.1f} MiB for max_ctx {args.max_ctx} (fp16)", file=out)
        print(f"schedule     {W} workers, {decode.n_instructions} decode instructions, {decode.n_counters} counters, "
              f"{rcfg.attn_splits} attention splits", file=out)
        if args.max_ctx > mc.max_position_embeddings:
            print(f"warning      max_ctx {args.max_ctx} > max_position_embeddings {mc.max_position_embeddings}", file=out)
        return 0
    finally:
        src.close()


def cmd_tokenize(args, out: TextIO) -> int:
    from .text.tokenizer import load_tokenizer

    tok = load_tokenizer(args.tokenizer or args.model)
    ids = tok.encode(args.text, add_special_tokens=not args.no_bos, split_special=not args.no_special)
    print(" ".join(str(i) for i in ids), file=out)
    print(" ".join(repr(tok.decode([i])) for i in ids), file=out)
    print(f"{len(ids)} tokens", file=out)
    return 0


def _messages(system: Optional[str], prompt: str):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    return msgs


def cmd_generate(args, out: TextIO, err: TextIO) -> int:
    te = _text_engine(args)
    try:
        if args.raw or te.chat_format is None:
            ids = te.text_prompt(args.prompt, add_bos=True)
        else:
            ids = te.chat_prompt(_messages(args.system, args.prompt), enable_thinking=not args.no_think)
        t0 = time.perf_counter()
        for ck in te.stream(ids, args.max_tokens, _sampling(args), args.stop or ()):
            out.write(ck.text)
            out.flush()
        c = te.last
        out.write("\n")
        dt = time.perf_counter() - t0
        print(f"[{c.prompt_tokens} prompt tokens ({c.cached_tokens} cached), {c.completion_tokens} generated, "
              f"finish: {c.finish_reason}, {dt:.2f} s, {c.completion_tokens / max(dt, 1e-9):.1f} tok/s measured on "
              f"device '{args.device}']", file=err)
        return 0
    finally:
        te.engine.close()


def cmd_chat(args, inp: TextIO, out: TextIO, err: TextIO) -> int:
    te = _text_engine(args)
    if te.chat_format is None:
        print("this model has no chat template; use `generate --raw`", file=err)
        te.engine.close()
        return 2
    system = args.system
    think = not args.no_think
    history: List[dict] = []
    sp = _sampling(args)
    print(f"chat with {args.model} ({te.chat_format.name}); /exit, /reset, /system TEXT, /think on|off", file=err)
    try:
        while True:
            out.write(">>> ")
            out.flush()
            line = inp.readline()
            if not line:
                break
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if line.startswith("/"):
                cmd, _, rest = line.partition(" ")
                if cmd in ("/exit", "/quit"):
                    break
                if cmd == "/reset":
                    history = []
                    print("[history cleared]", file=err)
                elif cmd == "/system":
                    system = rest or None
                    history = []
                    print("[system prompt set; history cleared]", file=err)
                elif cmd == "/think":
                    think = rest.strip() != "off"
                    print(f"[thinking {'on' if think else 'off'}]", file=err)
                else:
                    print(f"[unknown command {cmd}]", file=err)
                continue
            history.append({"role": "user", "content": line})
            msgs = ([{"role": "system", "content": system}] if system else []) + history
            from .text.chat import ChatError

            try:
                fitted = te.fit_chat(msgs, reserve=args.max_tokens, enable_thinking=think)
            except ChatError as e:
                print(f"[{e}]", file=err)
                history.pop()
                continue
            dropped = len(msgs) - len(fitted)
            if dropped:
                print(f"[context full: dropped {dropped} old message(s)]", file=err)
                history = [m for m in fitted if m["role"] != "system" or not system]
            ids = te.chat_prompt(fitted, enable_thinking=think)
            reply = []
            for ck in te.stream(ids, args.max_tokens, sp, args.stop or ()):
                out.write(ck.text)
                out.flush()
                reply.append(ck.text)
            out.write("\n")
            c = te.last
            print(f"[{c.completion_tokens} tokens, {c.finish_reason}, {c.cached_tokens} prompt tokens reused]",
                  file=err)
            history.append({"role": "assistant", "content": "".join(reply)})
        return 0
    finally:
        te.engine.close()


def cmd_serve(args, err: TextIO) -> int:
    from .server import OpenAIApp, make_server

    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.api_key:
        print(f"warning: serving on {args.host} without --api-key: anyone who can reach this port can use it",
              file=err)
    te = _text_engine(args)
    name = args.model_name or os.path.basename(os.path.normpath(args.model))

    def log(msg: str):
        print(time.strftime("%H:%M:%S ") + msg, file=err, flush=True)

    app = OpenAIApp(te, name, api_key=args.api_key, default_max_tokens=args.max_tokens, log=log)
    srv = make_server(app, args.host, args.port)
    log(f"serving {name} on http://{args.host}:{srv.server_address[1]}/v1 (batch 1, max_ctx {te.max_ctx})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        te.engine.close()
    return 0


# ---- argument parsing ------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m megakernel", description="megakernel LLM inference (UNTESTED ON GPU)")
    sub = ap.add_subparsers(dest="command", required=True)

    def model_args(p, device=True):
        p.add_argument("model", help="HF model directory or .gguf file")
        p.add_argument("--tokenizer", help="tokenizer directory or .gguf (default: the model)")
        p.add_argument("--max-ctx", type=int, default=8192, help="context length (KV cache size), default 8192")
        p.add_argument("--quant", choices=QUANT_CHOICES + ("auto",), default="auto",
                       help="weight formats: fp16 / int8 / int4 / int4-lm8 (int4, int8 LM head) / source "
                            "(keep GGUF Q8_0/Q4_0); default: source for GGUF, else fp16")
        p.add_argument("--workers", type=int, help="persistent workgroups (default: what fits co-resident)")
        p.add_argument("--gpu-spec", default="RX 7900 XTX", help="GPU spec for the scheduler's cost model")
        if device:
            p.add_argument("--device", choices=("hip", "emu"), default="hip")
            p.add_argument("--gpu", type=int, default=0, help="HIP device index")

    def sampling_args(p, max_tokens=512):
        p.add_argument("--max-tokens", type=int, default=max_tokens)
        p.add_argument("--temperature", type=float, default=0.7)
        p.add_argument("--top-p", type=float, default=0.9)
        p.add_argument("--top-k", type=int, default=0, help="0 = 64 (the GPU cap)")
        p.add_argument("--seed", type=int)
        p.add_argument("--greedy", action="store_true")
        p.add_argument("--stop", action="append", help="stop string (repeatable)")
        p.add_argument("--system", help="system prompt")
        p.add_argument("--no-think", action="store_true", help="Qwen3: disable thinking")

    p = sub.add_parser("info", help="model and plan summary (no GPU needed)")
    model_args(p, device=False)
    p = sub.add_parser("tokenize", help="show token ids (no GPU needed)")
    p.add_argument("model")
    p.add_argument("text")
    p.add_argument("--tokenizer")
    p.add_argument("--no-bos", action="store_true")
    p.add_argument("--no-special", action="store_true", help="treat special-token text as plain text")
    p = sub.add_parser("generate", help="one completion")
    model_args(p)
    sampling_args(p)
    p.add_argument("-p", "--prompt", required=True)
    p.add_argument("--raw", action="store_true", help="no chat template")
    p = sub.add_parser("chat", help="interactive chat")
    model_args(p)
    sampling_args(p)
    p = sub.add_parser("serve", help="OpenAI-compatible server")
    model_args(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model-name", help="model id reported by /v1/models")
    p.add_argument("--api-key", help="require 'Authorization: Bearer KEY'")
    p.add_argument("--max-tokens", type=int, default=1024, help="default max_tokens per request")
    return ap


def main(argv: Optional[Sequence[str]] = None, stdin: TextIO = None, stdout: TextIO = None,
         stderr: TextIO = None) -> int:
    inp, out, err = stdin or sys.stdin, stdout or sys.stdout, stderr or sys.stderr
    args = build_parser().parse_args(argv)
    try:
        if args.command == "info":
            return cmd_info(args, out)
        if args.command == "tokenize":
            return cmd_tokenize(args, out)
        if args.command == "generate":
            return cmd_generate(args, out, err)
        if args.command == "chat":
            return cmd_chat(args, inp, out, err)
        if args.command == "serve":
            return cmd_serve(args, err)
    except (ValueError, OSError) as e:  # UnsupportedModel, TokenizerError, DeviceError, ...
        print(f"error: {e}", file=err)
        return 1
    return 2
