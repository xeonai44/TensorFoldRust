#!/usr/bin/env python3
"""A quick Zig-vs-Rust serving comparison on the same model and queries.

Both servers start on the pinned Qwen3.5-2B checkpoint; the same prompts run
against each, the wall time and the completion tokens measured per request
(the usage object's completion_tokens is the engine's own count). Warmup
requests precede the timed ones.
"""
import json
import subprocess
import sys
import time
import urllib.request

ZIG_BIN = "/Volumes/llm/tensorfold/zig-out/native/bin/tensorfold-native"
RUST_BIN = "/Volumes/llm/tensorfold/rust/target/release/tensorfold-native"
MODEL = "/Volumes/llm/models/Qwen3.5-2B-MLX-4bit"

PROMPT = "Write a detailed explanation of how photosynthesis works, covering the light reactions and the Calvin cycle."
MAX_TOKENS = 256


def start(binary, port, name):
    proc = subprocess.Popen(
        [binary, "serve", MODEL, "--name", name, "--port", str(port),
         "--parallel", "1", "--context", "8192", "--no-thinking", "--max-tokens", "512"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 180
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{name} exited before serving")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            return proc
        except Exception:
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError(f"{name} never served")


def chat(port, prompt, max_tokens, temperature=0.0):
    body = json.dumps({
        "model": "m",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        payload = json.loads(r.read())
    wall = time.perf_counter() - t0
    usage = payload["usage"]
    return wall, usage, payload["choices"][0]["message"]["content"]


def bench(port, label, warmup=2, runs=5):
    for _ in range(warmup):
        chat(port, PROMPT, MAX_TOKENS)
    times, tokens, texts = [], [], []
    for _ in range(runs):
        wall, usage, text = chat(port, PROMPT, MAX_TOKENS)
        times.append(wall)
        tokens.append(usage["completion_tokens"])
        texts.append(text)
    total_t = sum(tokens)
    total_wall = sum(times)
    gen = max(total_wall, 1e-9)
    print(f"{label}:")
    for i, (t, n) in enumerate(zip(times, tokens)):
        print(f"  run {i+1}: {t:6.2f}s  {n:4d} tokens  {n / t:7.1f} tok/s")
    print(f"  total: {total_wall:.2f}s, {total_t} tokens -> "
          f"{total_t / gen:.1f} tok/s (mean {total_t / runs:.0f} tokens/reply)")
    return texts[0]


def main():
    print("starting the zig server...", flush=True)
    zig = start(ZIG_BIN, 18091, "zig-bench")
    try:
        print("starting the rust server...", flush=True)
        rust = start(RUST_BIN, 18092, "rust-bench")
        try:
            zig_text = bench(18091, "zig ")
            rust_text = bench(18092, "rust")
            same = zig_text == rust_text
            print(f"\nsame prompt, temperature 0: replies identical = {same}")
            print(f"zig reply head:  {zig_text[:100]!r}")
            print(f"rust reply head: {rust_text[:100]!r}")
        finally:
            rust.terminate()
    finally:
        zig.terminate()


if __name__ == "__main__":
    main()
