"""Tune every learned method on validation. Usage: python scripts/01_tune.py sprout"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from routing.experiment import Context, tune

for name in sys.argv[1:] or ["sprout", "routerbench"]:
    ctx = Context(name)
    print(name, json.dumps(tune(ctx, Path("results") / name), indent=1))
    np.save(f"cache/{name}_chat.npy", ctx.c_hat)
