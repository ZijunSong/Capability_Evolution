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

# 19:55 postmortem: this image ships torch 2.13.0+cu130 (with torchvision
# 0.28.0+cu130 — a CUDA-13 pair). On this node's 12.8 driver, cu130 CUDA init
# is fragile: the 18:59 run trained 10 steps on it fine, the 19:55 run got
# "driver too old (found version 12080)" -> devices 0 -> FATAL before any
# pip touched the stack. The in-process probe also LIES (module cache shows
# the version that imported first, not what CUDA dlopens). Fixes:
# (a) probe CUDA in a FRESH subprocess (disk truth, no cache masking);
# (b) if the probe is unhealthy, converge the WHOLE torch family onto the
#     proven 2.10.0 pins (torch 2.10.0 + torchvision 0.25.0, torchaudio
#     removed — exactly the end-state the webshop chain proved on this
#     container family) and re-probe; FATAL with nvidia-smi diagnostics only
#     if still broken.
import glob as _g, os as _os, shutil as _sh, site as _site

def _fresh_cuda_probe():
    _v = subprocess.run([sys.executable, "-c",
        "import torch; n=torch.cuda.device_count() if torch.cuda.is_available() else 0; "
        "print(torch.__version__, n)"],
        capture_output=True, text=True, timeout=300)
    _out = _v.stdout.strip()
    _parts = (_out.split() + ["?", "0"])[:2]
    try:
        _n = int(_parts[1])
    except ValueError:
        _n = -1
    return _v.returncode, _parts[0], _n, (_v.stderr.strip()[-200:] if _v.returncode else _out)

def _enforce_torch_family():
    print("enforcing proven torch family: torch==2.10.0 + torchvision==0.25.0, torchaudio removed", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchaudio"],
                   capture_output=True, text=True)
    _sp = _site.getsitepackages()[0]
    for _d in _g.glob(_os.path.join(_sp, "torchaudio*")):
        if _os.path.isdir(_d):
            _sh.rmtree(_d, ignore_errors=True)
        else:
            try: _os.remove(_d)
            except OSError: pass
    pip("torch==2.10.0", "torchvision==0.25.0", limit=1800)

_rc, _tv, _n, _diag = _fresh_cuda_probe()
print("fresh-proc CUDA probe:", _tv, _n, _diag, flush=True)
if _rc != 0 or not str(_tv).startswith("2.10.") or _n < MIN_GPUS:
    _enforce_torch_family()
    _rc, _tv, _n, _diag = _fresh_cuda_probe()
    print("post-enforce CUDA probe:", _tv, _n, _diag, flush=True)
    if _rc != 0 or not str(_tv).startswith("2.10.") or _n < MIN_GPUS:
        _smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.used",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
        sys.exit(f"[FATAL] CUDA unusable after family enforce: rc={_rc} torch={_tv} gpus={_n}\n"
                 f"{_diag}\nnvidia-smi:\n{_smi.stdout.strip()[:400]}")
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
# 19:55 postmortem (root cause): unpinned tilelang dragged torch to
# 2.13.0+cu130 (incompatible with the node's 12.8 driver). tilelang itself
# stays unpinned here, but a --no-deps install stops it from touching the
# torch pin; its runtime deps (only needed at kernel-JIT time) are pre-satied
# by the imports above.
pip("--no-deps", "tilelang", limit=900)
# 22:47 slave98 postmortem + 01:46 pjrzv postmortem (fix-LOCATION bug):
# tilelang's NVRTCKernelAdapter imports cuda.bindings.nvrtc, compiled against
# the image's cuda-python 13.3.1 headers (_HelperInputVoidPtr=112B). The
# image's stale cuda-bindings 12.9.x (104B) breaks that import, and the FIRST
# place the import chain executes is `import fla` inside the
# is_flash_linear_attention_available() probe BELOW — so the alignment must
# happen BEFORE that probe, not at chain end (the 01:46 run died exactly
# there: probe ran with plain 12.9.4, the chain-end fix never got a chance).
# Pin ==13.3.1 exactly (~=13.3 lets pip pick 13.5.0, which cuda-python 13.3.1
# also rejects). Later pip calls only WARN about torch's ==12.9.4 pin — the
# 23:11 run proves they do NOT re-install it (pip -q resolver warning is
# metadata-only), so an early real install sticks. Pure python binding layer;
# torch never imports it.
# 12:11 olk9n attempt-5 postmortem: ==13.3.1 INSTALLED successfully (pip
# confirmed "you have cuda-bindings 13.3.1") yet 20s later the fla probe STILL
# hit the 104B-vs-112B ABI error — reason unclear (possibly a stale pyx build
# inside the 13.3.1 wheel vs 13.5.0). The 23:11 round is the ONLY variant that
# empirically passed the fla probe on this image family: `~=13.3` resolved to
# 13.5.0 and fla imported fine. Revert to ~=13.3 (picks 13.5.0; the
# cuda-python "requires ~=13.3.1" line is a metadata-only warning that does
# not block the import) and fail-fast with diagnostics right after install.
pip("cuda-bindings~=13.3", limit=600)
_vcba = subprocess.run([sys.executable, "-c",
    "import cuda.bindings as cb, cuda.bindings.nvrtc; "
    "print('cb', cb.__version__, 'at', cb.__file__)"],
    capture_output=True, text=True, timeout=180)
print("post-install cuda.bindings probe:", (_vcba.stdout or _vcba.stderr[-250:]).strip(), flush=True)
if _vcba.returncode != 0:
    import sys as _s
    _s.exit("[FATAL] cuda.bindings ABI still broken right after install — "
            "check the printed module path for a shadowing site-dir")
# tilelang --no-deps leaves its import-time deps unfetched on a bare image;
# install them explicitly without letting pip touch torch.
# 20261125 uhlwm postmortem (webshop chain twin, 12:00:45): apache-tvm-ffi /
# torch-c-dlpack-ext / z3-solver are also required by tilelang 0.1.15's
# `import tvm` shim on a FRESH pod — the 11-24 runs only passed because the
# persistent 4tdfb container already had them. Dev-box smoke proved the set.
# 14:58 yxe6w postmortem (5 attempts, all identical, 15:10 root-cause re-audit):
# installing apache-tvm-ffi==0.1.12 OVER the vllm 0.29.0 image's pre-baked
# 0.1.11 (vllm pins ==0.1.11 exactly; tilelang 0.1.12 + tokenspeed-mla also
# pre-bake against it) SIGABRTs the first in-process fla import with
#   terminate called after throwing 'tvm::ffi::Error': TypeAttr `__ffi_repr__`
#   is already registered for type index 130
# (native FFI registry double-init — version-mismatched tvm_ffi stacks).
# DISCRIMINATING EVIDENCE: r1b (23:11, same vllm image, tilelang 0.1.15
# --no-deps, NO ffi upgrade — image-native 0.1.11 left in place) PASSED the
# fla probe; yxe6w (same image + ffi 0.1.12) aborted 5/5. Dev box (clean
# 0.1.12, no 0.1.11 history) and the songzijun-cto custom image (no pre-baked
# stack at all, x5e9v/uhlwm) both work with 0.1.12.
# FIX — probe-first adaptive: if tilelang already imports cleanly (any
# version, with its native ffi), SKIP the ffi trio + tvm installs entirely
# (exactly r1b's proven state). Only when tilelang import fails (fresh pod,
# no pre-baked stack — the uhlwm case) install the trio. Also drop
# pip("tvm") — the PyPI `tvm` 1.0.0 is a FINANCE package ("Time Value of
# Money", bin/tvm only); tilelang uses its own vendored tvm under
# tilelang/3rdparty/ (dev box: tvm spec None yet vendored import works).
_vtl0 = subprocess.run([sys.executable, "-c",
    "import tilelang; print('tilelang preinstalled ok')"],
    capture_output=True, text=True, timeout=180)
if _vtl0.returncode == 0:
    print("tilelang probe:", _vtl0.stdout.strip(), flush=True)
    print("SKIP apache-tvm-ffi/torch-c-dlpack-ext/z3-solver/tvm installs "
          "(image-native tvm stack present — yxe6w postmortem)", flush=True)
else:
    print("tilelang probe failed:", (_vtl0.stderr or _vtl0.stdout).strip()[-200:], flush=True)
    pip("apache-tvm-ffi==0.1.12", "torch-c-dlpack-ext", "z3-solver>=4.13.0,<4.15.5", limit=600)
    pip("ml_dtypes", "cloudpickle", limit=600)
pip("accelerate", limit=300)
# 14:58 yxe6w postmortem (5 attempts, all identical): right after `pip
# accelerate`, the IN-PROCESS fla probe died with a C-level abort —
#   terminate called after throwing 'tvm::ffi::Error': TypeAttr `__ffi_repr__`
#   is already registered for type index 130
# tvm_ffi's type registry is a PROCESS-GLOBAL singleton; something in this
# heredoc process (pip's runtime, or an earlier partial tvm import) had
# already initialized it, and `import fla` (→tilelang→tvm_ffi) hit the
# double-init guard and SIGABRT'd the whole heredoc python. The 4tdfb
# persistent container and the devbox never hit it — their import order
# differs (gradual manual installs, warm processes). Fix: run the fla probe
# in a FRESH subprocess — no shared registry, and the probe still validates
# exactly what the torchrun workers need (import fla on disk state).
_vfla = subprocess.run([sys.executable, "-c",
    "import fla; import transformers.utils as tu; "
    "print('fla ok', tu.is_flash_linear_attention_available())"],
    capture_output=True, text=True, timeout=300)
print(_vfla.stdout.strip() or _vfla.stderr.strip()[-250:], flush=True)
if _vfla.returncode != 0 or "True" not in _vfla.stdout:
    sys.exit("[FATAL] fla unavailable (fresh-proc probe)")

pip("termcolor", "tqdm", "nltk", "networkx", limit=900)
# 17:10 wicb9 postmortem (r7 attempt-1): fast-downward-textworld is an SDIST
# whose setup.py build hook calls `subprocess.check_call(['python',
# 'build.py'...])` — bare `python`. The vllm 0.29.0 image has python3 but NO
# bare `python` on PATH (the 11-24 r2 postmortem hit the same gap at chain
# line 1). The install dies in ~6s with FileNotFoundError('python') and the
# chain's pip() ignores the rc, so the failure surfaced only at the end-of-
# chain fresh-probe: ModuleNotFoundError: No module named 'fast_downward'.
# (Dev box has bare python via venv → built fine; 4tdfb persistent container
# had FD from earlier manual rounds.) Fix: symlink python→python3 before the
# FD install AND fail loud if the FD pip call fails.
import os, shutil
_pybin = os.path.dirname(sys.executable)
if not os.path.exists("/usr/local/bin/python") and shutil.which("python") is None:
    for _d in (_pybin, "/usr/local/bin"):
        try:
            os.symlink(sys.executable, os.path.join(_d, "python"))
            print("python symlink ->", os.path.join(_d, "python"), flush=True)
            break
        except OSError:
            pass
import shutil as _sh2
if shutil.which("python") is None:
    sys.exit("[FATAL] no bare python on PATH — fast-downward-textworld setup.py "
             "build hook requires it (wicb9 postmortem)")
if pip("fast-downward-textworld", limit=1800) != 0:
    sys.exit("[FATAL] fast-downward-textworld pip install failed (build needs "
             "cmake/make/g++ too — check compiler availability)")
if importlib.util.find_spec("textworld") is None:
    pip("textworld", limit=1800)
for _try in range(2):
    if pip("--no-deps", "-e", "/mnt/songzijun/datasets/alfworld_src", limit=1800) == 0:
        break
_vcb = subprocess.run([sys.executable, "-c",
    "import cuda.bindings.nvrtc, tilelang, fla; print('cuda-bindings+tilelang+fla ok')"],
    capture_output=True, text=True, timeout=180)
print(_vcb.stdout.strip() or _vcb.stderr.strip()[-300:], flush=True)
if _vcb.returncode != 0:
    sys.exit("[FATAL] cuda.bindings/tilelang import probe failed (ABI alignment lost)")
_v = subprocess.run([sys.executable, "-c",
    "import textworld, alfworld, fast_downward; fast_downward.load_lib(); print('tw+aw+fd ok')"],
    capture_output=True, text=True, timeout=180)
print(_v.stdout.strip() or _v.stderr.strip()[-300:], flush=True)
if _v.returncode != 0:
    sys.exit("[FATAL] fresh-process tw+aw+fd import probe failed")
print("ALFWORLD_DEPS_OK", flush=True)
PY
