echo "== dep preflight (proven e1 chain) =="
python3 - <<'PY'
import importlib.util, subprocess, sys
MIRROR = "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"
# 3vrhr postmortem: spacy requires newer packaging semantics (_adapt_possessive);
# the image's packaging is too old and spacy import dies without this upgrade.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-i", MIRROR,
                "--upgrade", "packaging>=23"], timeout=300)
TORCH_PIN = "torch==2.10.0"
TF_PIN = "transformers==5.17.0"
MIN_GPUS = int(__import__("os").environ.get("RSI_DEPS_MIN_GPUS", "8"))

def pip(*args, limit=900):
    print("pip", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-i", MIRROR, *args], timeout=limit)
    return r.returncode

need = []
# 18:50 postmortem: latest numpy (2.3+) breaks scipy's bundled array_api_compat
# (BLAS_SUPPORTS_FPE AttributeError) when spacy/scipy get installed after it.
# Pin to the torch/scipy-compatible line.
for mod, pkg in (("yaml", "pyyaml"), ("numpy", "numpy==2.2.6"), ("torch", TORCH_PIN), ("transformers", TF_PIN)):
    try:
        importlib.import_module(mod)
    except ImportError:
        need.append(pkg)
if need:
    pip(*need)

# force numpy onto the compatible line even when already installed
import importlib.metadata as _md
try:
    _nv = _md.version("numpy")
    if _nv.startswith("2.3") or _nv.startswith("2.4"):
        print("downgrading numpy", _nv, "-> 2.2.6", flush=True)
        pip("numpy==2.2.6")
except Exception:
    pass

import torch, transformers
n = torch.cuda.device_count() if torch.cuda.is_available() else 0
print("torch", torch.__version__, "devices", n, flush=True)
if not (torch.cuda.is_available() and n >= MIN_GPUS):
    sys.exit("[FATAL] CUDA unusable")
from transformers.models import qwen3_5  # noqa: F401
pip("flash-linear-attention==0.6.0", limit=600)
# r4 postmortem: the node's triton landed in the [3.4, 3.7.1) bad range — fla
# REFUSES gated chunk_bwd_dqkwg on Hopper there (incorrect-results guard, see
# fla #640) and the training backward died. Pin triton==3.8.0 (SearchAgent
# r10 lesson: the known-good pin for this flash-linear-attention version).
pip("triton==3.8.0", limit=900)
# r5 postmortem: pip installed 3.8.0 (warning-only conflict with torch 2.10's
# triton==3.6.0 pin) but the training process STILL imported 3.6.0 — the
# image-baked triton in another site dir wins the import. fla's OWN
# recommended alternative: install tilelang, which replaces the gated kernel
# path and bypasses the triton version guard entirely.
pip("tilelang", limit=900)
pip("accelerate", limit=300)
from transformers.utils import is_flash_linear_attention_available
if not is_flash_linear_attention_available():
    sys.exit("[FATAL] fla unavailable")

pip("termcolor", "tqdm", "nltk", "networkx", limit=900)
pip("fast-downward-textworld", limit=900)
if importlib.util.find_spec("textworld") is None:
    pip("textworld", limit=1800)
for _try in range(2):
    if pip("--no-deps", "-e", "/mnt/songzijun/datasets/alfworld_src", limit=1800) == 0:
        break
_v = subprocess.run([sys.executable, "-c",
    "import textworld, alfworld, fast_downward; fast_downward.load_lib(); print('tw+aw+fd ok')"],
    capture_output=True, text=True, timeout=180)
print(_v.stdout.strip() or _v.stderr.strip()[-300:], flush=True)
if _v.returncode != 0:
    sys.exit("[FATAL] fresh-process tw+aw+fd import probe failed")
print("ALFWORLD_DEPS_OK", flush=True)
PY
