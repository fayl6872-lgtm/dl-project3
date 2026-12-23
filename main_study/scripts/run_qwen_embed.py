"""Job 1: frozen Qwen3-Embedding-0.6B vectors, MPS float16, same truncation/row order as routing.encoder.
Finished 2048-row chunks are kept, so an interrupted run resumes."""
import hashlib, json, sys, time, numpy as np, torch
from common import *
from routing.encoder import ENCODERS, encode
m = load("qwen", "mps", torch.float16); BS, C = 8, 2048
ref = ROOT / ".cache/hf/hub/models--Qwen--Qwen3-Embedding-0.6B/refs/main"
for ds in ("sprout", "routerbench"):
    P = queries(ds)["prompt"].tolist(); parts = ROOT / "cache/parts" / ds; parts.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(P), C):
        f = parts / f"{i:06d}.npz"
        if f.exists(): continue
        t = time.time(); e = encode(m, P[i:i + C], BS); torch.mps.empty_cache()
        assert np.isfinite(e).all() and np.allclose(np.linalg.norm(e, axis=1), 1, atol=2e-3)
        tmp = f.with_suffix(".tmp.npz"); np.savez(tmp, e=e, s=time.time() - t); tmp.rename(f)
        print(f"{ds} {i + len(e)}/{len(P)} chunk {time.time() - t:.0f}s", flush=True)
    Z = [np.load(parts / f"{i:06d}.npz") for i in range(0, len(P), C)]
    E = np.concatenate([z["e"] for z in Z]).astype(np.float32); assert E.shape == (len(P), 1024)
    out = ROOT / "cache" / f"{ds}_qwen.npy"; np.save(out, E)
    out.with_suffix(".json").write_text(json.dumps(dict(encoder=ENCODERS["qwen"], seconds=float(sum(z["s"] for z in Z)), n=len(E), dim=1024,
        device="mps", dtype="float16", batch_size=BS, chunk=C, command=" ".join(sys.argv), hf_revision=ref.read_text().strip() if ref.is_file() else None,
        sha256=hashlib.sha256(out.read_bytes()).hexdigest(), hardware=hw()), indent=1))
    print("DONE", ds, E.shape, flush=True)
