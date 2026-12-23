"""Latency of a simulated router path, one query at a time: real encoder and surface features, then heads of the right
size with random weights and no standardisation. It times the computation, not a trained router, and no LLM call."""
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from routing.data import load
from routing.encoder import encode, load_encoder
from routing.features import surface_features
from routing.model import NeuralRouter

d = load("sprout"); prompts = d.queries["prompt"].iloc[np.random.default_rng(0).choice(d.index("test"), 220, replace=False)].tolist()
best = json.loads(Path("results/sprout/best_configs.json").read_text())["mlp"]; res = {}
cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if "model name" in l), platform.processor()) if Path("/proc/cpuinfo").exists() else platform.processor()
torch.set_num_threads(4)
for key in ("minilm", "bge"):
    enc = load_encoder(key); net = NeuralRouter(384 + 14, len(d.models), best["hidden"], 0.).eval(); W = np.random.rand(398, 13); T = {k: [] for k in ("encoder", "surface", "heads_and_rule", "total")}
    for p in prompts:
        t0 = time.perf_counter(); e = encode(enc, [p]); t1 = time.perf_counter(); s = surface_features([p]); t2 = time.perf_counter()
        x = np.concatenate([e, s], 1)
        with torch.inference_mode(): q = torch.sigmoid(net(torch.as_tensor(x))).numpy()
        np.argmax(q - .01 * np.exp(np.clip(x @ W, -5, 5)), 1); t3 = time.perf_counter()
        for k, v in zip(T, (t1 - t0, t2 - t1, t3 - t2, t3 - t0)): T[k].append(v * 1e3)
    res[key] = {k: dict(median_ms=float(np.median(v[20:])), p95_ms=float(np.quantile(v[20:], .95))) for k, v in T.items()}
    res[key]["encoder_params"] = sum(p.numel() for p in enc.parameters())
res["setup"] = dict(cpu=cpu, threads=4, torch=torch.__version__, queries=200, warmup=20, batch=1, dtype="bfloat16 autocast")
Path("results/latency_cloud.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
