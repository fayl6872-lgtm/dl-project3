import platform, subprocess, sys
from pathlib import Path
import torch, transformers, sentence_transformers
import pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
REV = {}
def queries(ds):
    return pq.read_table(ROOT / "data" / ds / "queries.parquet").to_pandas(ignore_metadata=True, integer_object_nulls=True)
def hw():
    s = lambda k: subprocess.check_output(["sysctl", "-n", k], text=True).strip()
    return dict(chip=s("machdep.cpu.brand_string"), memory_gb=int(s("hw.memsize")) / 2**30, cpu_cores=int(s("hw.ncpu")), gpu_cores=16,
                macos=platform.mac_ver()[0], python=platform.python_version(), torch=torch.__version__,
                transformers=transformers.__version__, sentence_transformers=sentence_transformers.__version__)
def load(key, device, dtype):
    from sentence_transformers import SentenceTransformer
    from routing.encoder import ENCODERS
    name, L = ENCODERS[key]
    m = SentenceTransformer(name, device=device, model_kwargs={"dtype": dtype}); m.max_seq_length = L
    assert next(m.parameters()).dtype == dtype
    return m
