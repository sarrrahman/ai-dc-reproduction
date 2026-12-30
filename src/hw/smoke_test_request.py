"""Send one request (--duration 0) or a steady load to the local vLLM server."""
import argparse
import json
import time
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic")
ap.add_argument("--duration", type=float, default=0)
ap.add_argument("--out", type=Path, default=Path("results/logs/week1_pc_checks/vllm_smoke_test.json"))
a = ap.parse_args()
body = json.dumps({"model": a.model, "max_tokens": 128, "temperature": 0,
                   "messages": [{"role": "user", "content": "Explain GPU frequency scaling briefly."}]}).encode()
results, start = [], time.monotonic()
while True:
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        usage = json.load(resp).get("usage", {})
    results.append({"latency_s": round(time.perf_counter() - t0, 4), "usage": usage})
    print(results[-1])
    if time.monotonic() - start >= a.duration:
        break
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(results, indent=2))
