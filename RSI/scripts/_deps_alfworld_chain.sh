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
    # [2026-11-29 M2-line marker] pip slow-window kill: attempt-0 of t-tau5u hit
    # TimeoutExpired after exactly 30min on this install (11:56:55->12:26:55).
    # 1800->3600s, pure relaxation, success path unchanged.
    pip("torch==2.10.0", "torchvision==0.25.0", limit=3600)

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
# 02:25 yphbb attempt-6 postmortem (e2line): `pip accelerate` sitting AFTER the
# shadow-removal block let its resolver REPAIR torch's pins — it actively
# downgraded triton back to 3.6.0 and cuda-bindings back to 12.9.4 (the pip
# conflict lines at 02:25:00 prove real reinstalls, NOT metadata-only
# warnings), undoing the shadow-removal + triton==3.8.0 install and dying the
# fla probe's version assert. Any pip call that pulls torch into its
# resolution graph can do this. Fix: install accelerate EARLY (before the
# removal block, its deps numpy/packaging/torch are pinned above, psutil is
# image-baked) and with --no-deps so its resolver never touches our pins.
pip("--no-deps", "accelerate", limit=300)
pip("flash-linear-attention==0.6.0", limit=600)
# r4 postmortem: the node's triton landed in the [3.4, 3.7.1) bad range — fla
# REFUSES gated chunk_bwd_dqkwg on Hopper there (incorrect-results guard, see
# fla #640) and the training backward died. Pin triton==3.8.0 (SearchAgent
# r10 lesson: the known-good pin for this flash-linear-attention version).
pip("triton==3.8.0", limit=900)
# 20261128 r3 fix (legh5 attempt-1 postmortem, follows the tilelang==0.1.15 pin
# which did NOT fix the death): the pod logs prove which tilelang actually RAN
# via the jit/kernel.py log line numbers — 5gpao attempts = 0.1.11 (image-baked,
# its unpinned pip install of 0.1.16 failed silently because the mirror has NO
# 0.1.16 even today), legh5 attempt-1 = 0.1.15 (pin worked, pip won the import).
# BOTH versions compile the fla gated_delta_rule BACKWARD kernel "successfully"
# and then cuModuleLoadData rejects the module (CUDA_ERROR_INVALID_IMAGE, all 8
# ranks) — on TWO different nodes (slave112, slave132). The kernel is compiled
# per-call with HV (linear_num_value_heads) as a compile-time constant:
# 9B=32 works, 27B=48 has never produced a loadable module on any tilelang
# version we can install. So: stop using the tilelang backend entirely and run
# fla's default TRITON implementation instead, with the known-good triton
# (SearchAgent r10 pin for fla 0.6.0) guaranteed to win the import — the
# image-baked triton 3.6.0 sits in fla's [3.4, 3.7.1) Hopper refusal range
# (chunk_o.py raises), so a plain pip install is not enough (r5 postmortem).
# 20261128 e2line fix (4ddzx attempt-6 traceback + vn40i 01:36 NameError
# postmortem): the --target install above was INERT — a python heredoc cannot
# export PYTHONPATH to the parent shell, so nothing ever picked the target dir
# up, and the bash `rm -rf` line inside this python heredoc NameError'd every
# attempt at STAGE 1. Replaced by deterministic shadow-removal: rename every
# triton*/tilelang* dir in every site dir, then install the pins fresh.
# Result = the E1-r2 GREEN state, reproduced deterministically: tilelang
# unimportable -> fla's backends dispatcher falls through to its TRITON
# backend (try/except tolerance proven on E1-r2 pods, where the broken
# cuda-bindings ABI killed tilelang's import exactly this way and 9B backward
# trained green), and triton 3.8.0 (SearchAgent r10 known-good; fla Hopper
# guard allows >=3.7.1) wins the import. Fresh-subproc hard-fail below if
# tilelang is somehow still importable — that is the state that produced
# CUDA_ERROR_INVALID_IMAGE on legh5/4ddzx/5gpao (tilelang 0.1.11 image-baked,
# 0.1.15, 0.1.16 all JIT-"succeed" then die in cuModuleLoadData, 9B and 27B,
# two nodes).
for _sd in sorted(set(_site.getsitepackages() + ["/usr/local/lib/python3.12/dist-packages",
                                                 "/usr/lib/python3/dist-packages"])):
    if not _os.path.isdir(_sd):
        continue
    for _d in sorted(set(_g.glob(_os.path.join(_sd, "triton")) +
                         _g.glob(_os.path.join(_sd, "triton-[0-9]*")) +
                         _g.glob(_os.path.join(_sd, "tilelang")) +
                         _g.glob(_os.path.join(_sd, "tilelang-[0-9]*")) +
                         _g.glob(_os.path.join(_sd, "triton-*.dist-info")) +
                         _g.glob(_os.path.join(_sd, "tilelang-*.dist-info")))):
        if _d.endswith(".rsi_disabled") or not _os.path.exists(_d):
            continue
        try:
            _os.rename(_d, _d + ".rsi_disabled")
            print("  shadow-removed:", _d, flush=True)
        except OSError as _e:
            # 02:07 yphbb attempt-1: renaming an IMAGE-LOWER-LAYER dir on this
            # overlayfs raises EXDEV (Invalid cross-device link) — triton
            # renamed only because the line-97 pip had already copied it up;
            # untouched tilelang dirs always fail. Fall back to deletion:
            # pods are fresh per attempt and the image re-bakes next attempt,
            # so nothing worth preserving.
            _sh.rmtree(_d, ignore_errors=True)
            if _os.path.exists(_d):
                sys.exit("[FATAL] cannot neutralize shadow dir " + _d
                         + " (rename " + repr(_e) + " and rmtree left it in place)")
            print("  shadow-removed (rmtree fallback, EXDEV):", _d, flush=True)
pip("triton==3.8.0", limit=900)
_vtl = subprocess.run([sys.executable, "-c", "import tilelang"],
                      capture_output=True, text=True, timeout=180)
if _vtl.returncode == 0:
    _loc = subprocess.run([sys.executable, "-c",
                           "import importlib.util as _u; _s=_u.find_spec('tilelang'); "
                           "print(_s.origin if _s else '?')"],
                          capture_output=True, text=True, timeout=60)
    sys.exit("[FATAL] tilelang STILL importable after shadow-removal ("
             + (_loc.stdout.strip() or "?") + ") — fla would pick its tilelang "
             "backend and die in cuModuleLoadData (legh5/4ddzx/5gpao)")
# r5 postmortem: pip installed 3.8.0 (warning-only conflict with torch 2.10's
# triton==3.6.0 pin) but the training process STILL imported 3.6.0 — the
# image-baked triton in another site dir wins the import. fla's OWN
# recommended alternative: install tilelang, which replaces the gated kernel
# path and bypasses the triton version guard entirely.
# 19:55 postmortem (root cause): unpinned tilelang dragged torch to
# 2.13.0+cu130 (incompatible with the node's 12.8 driver). A --no-deps install
# stops it from touching the torch pin; its runtime deps (only needed at
# kernel-JIT time) are pre-satied by the imports above.
# 20261128 5gpao postmortem (27B T3am smoke, all 6 attempts): "stays unpinned"
# was itself the bug — tilelang 0.1.16 released 2026-11-27, ONE DAY after the
# 9B 42-step formal training last resolved this install to 0.1.15. On 0.1.16
# the fla gated_delta_rule BACKWARD kernel (chunk_bwd_dqkwg via
# fla/ops/common/backends/tilelang) JIT-compiles "successfully" but
# cuModuleLoadData rejects the produced module with CUDA_ERROR_INVALID_IMAGE
# on all 8 ranks; the backward-only TileLang JIT in the train log (forward
# never hits it) matches exactly. Pin ==0.1.15: the version r1b (23:11, same
# image family) proved importable and the 9B formal training ran 42 optimizer
# steps on, and the version the dep-preinstall block below was written for.
# 20261128 e2line: NOT installed anymore — see the shadow-removal block above.
# tilelang (any version installable on this image family: 0.1.11 image-baked,
# 0.1.15, 0.1.16) produces CUDA_ERROR_INVALID_IMAGE for the fla
# gated_delta_rule BACKWARD kernel on both 9B (4ddzx attempt-6) and 27B
# (legh5, two nodes). The green path is fla's TRITON backend (E1-r2 proof:
# its pods trained the same kernel green precisely when tilelang was dead).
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
# tilelang is DISABLED by design since the 20261128 e2line shadow-removal
# block above: fla's backends dispatcher must fall through to the TRITON
# backend, so `import tilelang` must fail. The apache-tvm-ffi /
# torch-c-dlpack-ext / z3-solver trio below existed ONLY to satisfy
# `import tilelang` on bare pods (uhlwm postmortem) — installing it now would
# be both pointless and actively dangerous (yxe6w postmortem: ffi==0.1.12
# over this image's pre-baked 0.1.11 SIGABRTs the first in-process fla
# import). Kept here as history only; skipped entirely.
# accelerate moved ABOVE the shadow-removal block with --no-deps
# (02:25 yphbb attempt-6 postmortem: its resolver repaired torch's pins
# and reverted triton to 3.6.0).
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
# szj r4 hedge on top of the e2line accelerate fix: if ANY pip call after the
# triton install ever pulls torch back into its resolver graph (the 02:25
# failure mode) or a second baked copy exists somewhere the hardcoded list
# misses, the probe assert must (a) print WHERE the wrong triton came from
# (__file__) and (b) get one self-healing chance: sweep EVERY live sys.path
# entry, reinstall, re-probe. Only then FATAL.
def _sweep_tl():
    import glob as _g2, os as _o2, shutil as _s2
    _n = 0
    for _pd in list(sys.path) + ["/usr/local/lib/python3.12/dist-packages",
                                 "/usr/lib/python3/dist-packages",
                                 "/usr/lib/python3.12/dist-packages"]:
        if not _pd or not _o2.path.isdir(_pd):
            continue
        for _d in sorted(set(_g2.glob(_o2.path.join(_pd, "triton")) +
                             _g2.glob(_o2.path.join(_pd, "triton-[0-9]*")) +
                             _g2.glob(_o2.path.join(_pd, "tilelang")) +
                             _g2.glob(_o2.path.join(_pd, "tilelang-[0-9]*")) +
                             _g2.glob(_o2.path.join(_pd, "triton-*.dist-info")) +
                             _g2.glob(_o2.path.join(_pd, "tilelang-*.dist-info")))):
            if _d.endswith(".rsi_disabled") or not _o2.path.exists(_d):
                continue
            _s2.rmtree(_d + ".rsi_disabled", ignore_errors=True)
            try:
                _o2.rename(_d, _d + ".rsi_disabled")
            except OSError:
                if _o2.path.isdir(_d) and not _o2.path.islink(_d):
                    _s2.rmtree(_d, ignore_errors=True)
                else:
                    try: _o2.remove(_d)
                    except OSError: pass
            print("  hedge-sweep removed:", _d, flush=True)
            _n += 1
    print(f"  hedge sweep purged {_n} paths", flush=True)
    return _n

def _fla_probe():
    return subprocess.run([sys.executable, "-c",
        "import triton, fla; import transformers.utils as tu; "
        "assert triton.__version__ == '3.8.0', 'triton=' + triton.__version__ "
        "+ ' from ' + triton.__file__; "
        "print('fla ok triton', triton.__version__, tu.is_flash_linear_attention_available())"],
        capture_output=True, text=True, timeout=300)
_vfla = _fla_probe()
if _vfla.returncode != 0 or "True" not in _vfla.stdout:
    print("first fla probe failed:", (_vfla.stderr or _vfla.stdout)[-350:], flush=True)
    _sweep_tl()
    pip("triton==3.8.0", limit=900)
    _vfla = _fla_probe()
print(_vfla.stdout.strip() or _vfla.stderr.strip()[-250:], flush=True)
if _vfla.returncode != 0 or "True" not in _vfla.stdout:
    sys.exit("[FATAL] fla unavailable (fresh-proc probe, after hedge sweep + reinstall)")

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
if pip("fast-downward-textworld", limit=3600) != 0:
    sys.exit("[FATAL] fast-downward-textworld pip install failed (build needs "
             "cmake/make/g++ too — check compiler availability)")
if importlib.util.find_spec("textworld") is None:
    pip("textworld", limit=3600)
for _try in range(2):
    if pip("--no-deps", "-e", "/mnt/songzijun/datasets/alfworld_src", limit=3600) == 0:
        break
_vcb = subprocess.run([sys.executable, "-c",
    "import triton, fla; assert triton.__version__ == '3.8.0', triton.__version__; "
    "print('triton+fla ok (tilelang intentionally dead)')"],
    capture_output=True, text=True, timeout=180)
print(_vcb.stdout.strip() or _vcb.stderr.strip()[-300:], flush=True)
if _vcb.returncode != 0:
    sys.exit("[FATAL] triton/fla end-of-chain probe failed (shadow-removal state lost)")
_v = subprocess.run([sys.executable, "-c",
    "import textworld, alfworld, fast_downward; fast_downward.load_lib(); print('tw+aw+fd ok')"],
    capture_output=True, text=True, timeout=180)
print(_v.stdout.strip() or _v.stderr.strip()[-300:], flush=True)
if _v.returncode != 0:
    sys.exit("[FATAL] fresh-process tw+aw+fd import probe failed")
print("ALFWORLD_DEPS_OK", flush=True)
PY
