echo "== dep preflight (webshop chain, eval-r12-proven) =="
python3 - <<'PY'
import importlib, importlib.util, subprocess, sys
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

# 19:55 postmortem (alfworld t3am, carried over): this image family ships
# torch 2.13.0+cu130; on a 12.8 driver cu130 CUDA init is FRAGILE (trained
# fine at 18:59, devices-0 FATAL at 19:55 before pip touched anything), and
# an in-process probe lies (module cache vs what CUDA dlopens). Fresh-subproc
# probe first; only if unhealthy converge the whole torch family onto the
# proven pins and re-probe (mirrors the alfworld chain head guard).
import glob as _gh, os as _osh, shutil as _shh, site as _siteh

def _fresh_cuda_probe_w():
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

def _enforce_torch_family_w():
    print("enforcing proven torch family: torch==2.10.0 + torchvision==0.25.0, torchaudio removed", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchaudio"],
                   capture_output=True, text=True)
    _sp = _siteh.getsitepackages()[0]
    for _d in _gh.glob(_osh.path.join(_sp, "torchaudio*")):
        if _osh.path.isdir(_d):
            _shh.rmtree(_d, ignore_errors=True)
        else:
            try: _osh.remove(_d)
            except OSError: pass
    pip("torch==2.10.0", "torchvision==0.25.0", limit=1800)

_rc, _tv, _n, _diag = _fresh_cuda_probe_w()
print("fresh-proc CUDA probe:", _tv, _n, _diag, flush=True)
if _rc != 0 or not str(_tv).startswith("2.10.") or _n < MIN_GPUS:
    _enforce_torch_family_w()
    _rc, _tv, _n, _diag = _fresh_cuda_probe_w()
    print("post-enforce CUDA probe:", _tv, _n, _diag, flush=True)
    if _rc != 0 or not str(_tv).startswith("2.10.") or _n < MIN_GPUS:
        _smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.used",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
        sys.exit(f"[FATAL] CUDA unusable after family enforce: rc={_rc} torch={_tv} gpus={_n}\n"
                 f"{_diag}\nnvidia-smi:\n{_smi.stdout.strip()[:400]}")
from transformers.models import qwen3_5  # noqa: F401
pip("flash-linear-attention==0.6.0", limit=600)
# ALFWorld r4/r5 postmortem carried over: the node's triton lands in the
# [3.4, 3.7.1) Hopper bad range and image-baked 3.6.0 shadows a pip upgrade —
# pin 3.8.0 (fla's Hopper guard allows >=3.7.1).
# 20261128 spvy7 + oowzq postmortems: the e2line shadow-removal block DOES NOT
# BELONG HERE — the mid-chain `--ignore-installed` big block (engine deps +
# torch==2.10.0 re-pin, see "torch==2.10.0", "torchvision==0.25.0" below)
# makes pip REINSTALL triton==3.6.0 as torch's exact-pinned dependency,
# resurrecting the shadow AFTER any early removal (oowzq proof: shadow
# removed 12:11:12, probe still saw 3.6.0 at the same path 12:17:01). The
# canonical shadow-removal + fresh-install + tilelang-absence gate therefore
# lives at CHAIN END, after the LAST pip call that can touch triton (see the
# final ABI probe at the bottom). tilelang itself stays disabled by design
# for the 27B line: HV=48 is a model property (legh5/4ddzx/5gpao — every
# installable tilelang dies at cuModuleLoadData on the fla
# gated_delta_rule BACKWARD), and the entry exports FLA_TILELANG=0.
pip("triton==3.8.0", limit=900)
# 22:47 slave98 + 01:46 pjrzv postmortem (fix-LOCATION bug, see
# _deps_alfworld_chain.sh for the full resolver-dance analysis): tilelang's
# nvrtc adapter needs cuda-bindings aligned with the image's cuda-python
# 13.3.1 BEFORE the fla probe below imports it — a chain-end install never
# gets a chance because the probe dies first.
# 12:11 olk9n attempt-5 postmortem (twin of the alfworld chain comment):
# ==13.3.1 installed OK but the ABI error persisted; `~=13.3` -> 13.5.0 is the
# only empirically-proven-passing variant (23:11 round). Fail-fast probe right
# after install so a shadowing site-dir shows up in one glance.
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
# 20261125 uhlwm + 14:58 yxe6w postmortems: the apache-tvm-ffi /
# torch-c-dlpack-ext / z3-solver trio existed ONLY to satisfy `import
# tilelang` on bare pods (and the ffi upgrade itself SIGABRT'd fla on this
# image family — yxe6w). 20261128 spvy7: tilelang is DISABLED by design for
# the 27B line (see the shadow-removal block above) — the trio would be both
# pointless and dangerous (it could make tilelang importable again). Kept
# here as history only; skipped entirely.
pip("accelerate", limit=300)  # tiny_hf low_cpu_mem_usage streaming loader
# 20:02 postmortem (webshop_t2am round-6, 4tdfb): the image bakes torchvision
# 0.28.0+cu130 (compiled against torch 2.13). After the big block re-pins
# torch to 2.10, transformers' AutoTokenizer chain hits image_utils.py →
# `from torchvision.io import ...` and dies with `RuntimeError: operator
# torchvision::nms does not exist` (ABI mismatch, same mixed-tree class as
# scipy _propack). NOTHING in the RSI/webshop stack uses torchvision, but
# transformers guards it with is_torchvision_available() — the big block
# below uninstalls torchvision/torchaudio and re-pins the torch family on
# the torch-2.10-matched line (torchvision==0.25.0 / torchaudio==2.10.0),
# so the import stays available AND abi-consistent.
# r3: causal-conv1d install attempt REMOVED — its sdist build pulls torch
# 2.15+cu132 into the isolated build env and times out fetching a prebuilt
# wheel from GitHub (~3.5 min wasted); even a successful build would be an
# ABI mismatch against runtime torch 2.10. The transformers reference
# fallback is slower but correct (E0 passed G1-G4 on it).
# 14:58 yxe6w postmortem (twin of the alfworld chain fix): the IN-PROCESS fla
# probe can SIGABRT the whole heredoc python with a tvm::ffi double-init
# abort (TypeAttr `__ffi_repr__` already registered) — tvm_ffi's registry is
# process-global and the pip-heavy heredoc process may have initialized it
# once already. Fresh-subprocess probe: same disk-state validation, no
# shared registry.
_vfla = subprocess.run([sys.executable, "-c",
    "import fla; import transformers.utils as tu; "
    "print('fla ok', tu.is_flash_linear_attention_available())"],
    capture_output=True, text=True, timeout=300)
print(_vfla.stdout.strip() or _vfla.stderr.strip()[-250:], flush=True)
if _vfla.returncode != 0 or "True" not in _vfla.stdout:
    sys.exit("[FATAL] fla unavailable (fresh-proc probe)")
import os, site
fm = "/mnt/songzijun/datasets/webshop/frozen_goals.json"
if not os.path.isfile(fm):
    sys.exit(f"[FATAL] webshop frozen goals missing: {fm}")
# Domain deps: WebShop engine chain (eval r12-proven block; fresh nodes start
# WITHOUT them — appworld r1 died on exactly this gap). Panel workers hit
# these imports per-task, so a missing dep would skip the whole domain.
# torch/transformers re-pinned INSIDE the chain: 4uavu (slave83) proved pip's
# resolver can pull torch 2.15+cu132 as a transitive dep (pyserini/spacy tree)
# when --ignore-installed hides the installed 2.10 metadata — cu13x build on a
# 12.8 driver = cuda unavailable = instant policy failure.
# 19:31 postmortem (webshop_t3am round-4, 4tdfb): --ignore-installed OVERWRITES
# the image's numpy/scipy IN PLACE (no uninstall) → mixed py/.so trees. numpy's
# flat layout survived the overwrite; scipy did NOT — torchrun died at
# transformers→AutoTokenizer→sklearn→scipy.sparse.linalg._svdp with
# `cannot import name '_spropack'`. The chain's fresh probe (`import scipy`)
# is lazy and never touches _propack, so it sailed through. Fix: cleanly
# uninstall BOTH first (pip RECORD + leftover-dir wipe, which also heals
# earlier mixed overwrites on this reused container) so the big block lays
# down fresh trees from scratch.
import glob as _glob, shutil as _shutil
_sp_dir0 = site.getsitepackages()[0]
for _pkg in ("numpy", "scipy"):
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", _pkg],
                   capture_output=True, text=True)
for _d in _glob.glob(os.path.join(_sp_dir0, "numpy*")) + \
          _glob.glob(os.path.join(_sp_dir0, "scipy*")):
    if os.path.isdir(_d):
        _shutil.rmtree(_d, ignore_errors=True)
    else:
        try: os.remove(_d)
        except OSError: pass
print("numpy/scipy cleanly wiped pre-block (mixed-tree heal)", flush=True)
# 20:01 postmortem (6th failure): torch re-pinned to 2.10 but the image's
# torchvision 0.28.0+cu130 (compiled against torch 2.13) stayed — its C++
# ops fail to register against torch 2.10 (`operator torchvision::nms does
# not exist`), and transformers' Qwen3_5 image-processing chain imports
# torchvision → AutoModelForCausalLM dies. Pin the whole torch family.
# (pip() helper hardcodes `install` — call the module directly for uninstall.)
# 20:16 postmortem (7th failure): torchvision 0.25.0 landed fine, but
# torchaudio==2.10.0 EXTRACTED OVER the image's 2.11.0 .so without
# uninstalling → `PyInit__torchaudio` missing. vLLM's audio path never runs
# here, and transformers 5.17.0 guards torchaudio behind
# is_torchaudio_available() (dev box has NO torchaudio and works) — a CLEAN
# uninstall + leftover wipe is safer than another overlay wheel.
_torch_fam = ("torchvision", "torchaudio")
_un = subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", *_torch_fam],
                     capture_output=True, text=True)
for _pkg in _torch_fam:
    for _d in _glob.glob(os.path.join(site.getsitepackages()[0], _pkg + "*")):
        if os.path.isdir(_d):
            _shutil.rmtree(_d, ignore_errors=True)
        else:
            try: os.remove(_d)
            except OSError: pass
print("torch family pre-cleaned (torchvision+torchaudio removed)", flush=True)
pip("--ignore-installed", "beautifulsoup4", "thefuzz", "spacy", "flask",
    "pyserini==2.0.0", "rank_bm25==0.2.2", "rich", "tqdm", "gym==0.26.2",
    "emoji", "unidecode", "nltk", "selenium",
    # explicitly listed pins survive --ignore-installed (transitive deps do
    # NOT: with --ignore-installed pip treats numpy/scipy as absent and floats
    # them to latest — 2.5.5 numpy broke numpy.testing against stale .so).
    "numpy==2.2.6", "scipy==1.15.3",
    "torch==2.10.0", "torchvision==0.25.0",
    "transformers==5.17.0", limit=900)
# 19:29 postmortem (5th failure): even with numpy/scipy explicitly pinned in
# the block, --ignore-installed EXTRACTS OVER the image's newer tree without
# uninstalling it. The image's scipy 1.17 _propack .so (no _spropack symbol)
# survived next to 1.15.3 .py files — `import scipy.sparse.csgraph` died in
# torchrun via transformers→sklearn→scipy. The ONLY clean fix: delete every
# numpy*/scipy* dir (incl. dist-info) and reinstall WITHOUT --ignore-installed
# so pip owns a fresh, self-consistent tree.
import glob as _glob, shutil as _shutil
for _pkg in ("numpy", "scipy"):
    for _d in _glob.glob(os.path.join(site.getsitepackages()[0], _pkg + "*")):
        _shutil.rmtree(_d, ignore_errors=True)
        print("rm -rf stale", _d, flush=True)
pip("numpy==2.2.6", "scipy==1.15.3", limit=600)
# 18:50 postmortem: that big --ignore-installed block can float numpy back up
# (spacy/thinc pull the latest) and --ignore-installed leaves the old tree in
# place — mixed python files + stale C extensions, then `import numpy.testing`
# dies with _blas_supports_fpe AttributeError and takes scipy/cleantext/spacy
# down with it. Re-pin numpy onto the compatible line and verify it imports
# CLEANLY before touching cleantext/spacy below.
_nv = _md.version("numpy") if importlib.util.find_spec("numpy") else "absent"
if not _nv.startswith("2.2."):
    print("re-pinning numpy", _nv, "-> 2.2.6 after big pip block", flush=True)
    pip("numpy==2.2.6")
# 19:17 postmortem: the sys.modules purge + re-import CANNOT work in-process —
# numpy's C extensions refuse to load twice per process ("cannot load module
# more than once per process"), and this chain's head already imported numpy.
# Verification (and every later import that touches numpy) must happen in a
# FRESH process, exactly like the torch guard below.
_sp = subprocess.run([sys.executable, "-c",
    "import numpy, numpy.testing, scipy; "
    "from scipy.sparse import csgraph, linalg; "  # the 19:29 torchrun crash path (sklearn→scipy.sparse.csgraph→svdp→_propack)
    "from sklearn.utils._param_validation import Interval; "
    # the 20:02 torchrun crash path (transformers→image_utils→torchvision)
    "import torch, torchvision; print('tv', torchvision.__version__); "
    "print('numpy', numpy.__version__, '| scipy', scipy.__version__, '| import clean')"],
    capture_output=True, text=True, timeout=300)
print((_sp.stdout or _sp.stderr[-300:]).strip(), flush=True)
if _sp.returncode != 0 or "import clean" not in _sp.stdout:
    sys.exit(f"[FATAL] numpy/scipy import still broken after re-pin: {_sp.stderr.strip()[-300:]}")
SP_DIR = site.getsitepackages()[0]
DEPS_TGZ = "/mnt/songzijun/datasets/webshop/_deps/cleantext-1.1.4-sitepkg.tgz"
if os.path.isfile(DEPS_TGZ):
    import tarfile
    with tarfile.open(DEPS_TGZ) as tf:
        tf.extractall(SP_DIR)
    print("cleantext unpacked from _deps")
else:
    sys.exit(f"[FATAL] cleantext site-packages tgz missing: {DEPS_TGZ}")
# 19:17b: same fresh-process rule for the domain imports — the main process
# holds whatever numpy was on disk at HEAD time in sys.modules, so in-process
# imports here would re-use the stale/mixed one no matter what pip just wrote.
# Everything below verifies via subprocess; training itself (torchrun) is a
# fresh process and will see the disk state these probes validated.
_sp2 = subprocess.run([sys.executable, "-c",
    # 20:02 round-6 lesson: validate the REAL training import chain, not just
    # domain deps — AutoTokenizer/AutoModelForCausalLM are exactly where
    # rounds 4/6 died (transformers→sklearn→scipy._propack and
    # transformers→image_utils→torchvision).
    "from transformers import AutoTokenizer, AutoModelForCausalLM; "
    "import bs4, thefuzz, spacy, cleantext, rank_bm25; print('domain+hf imports clean')"],
    capture_output=True, text=True, timeout=300)
print((_sp2.stdout or _sp2.stderr[-300:]).strip(), flush=True)
# 20:18 postmortem (round-7): the round-6 probe upgrade changed the success
# marker to "domain+hf imports clean" but left the assertion matching the OLD
# marker "domain imports clean" — a probe that PASSED was judged FATAL (empty
# stderr exposed the self-inflicted bug). Match the current marker.
if _sp2.returncode != 0 or "domain+hf imports clean" not in _sp2.stdout:
    sys.exit(f"[FATAL] webshop domain imports broken: {_sp2.stderr.strip()[-300:]}")
# post-chain torch guard (4uavu lesson): fail loud before 8 GPUs burn.
# Third-run fix (19:07): this chain's head already imported the IMAGE-baked
# torch (2.13 on 4tdfb-class images) — `import torch` here would hit
# sys.modules and report the stale version even though the big pip block
# re-pinned 2.10 on disk. Probe with a FRESH subprocess so the guard checks
# what training will actually import, not this process's cached module.
_t = subprocess.run([sys.executable, "-c",
    "import torch; print(torch.__version__, torch.cuda.is_available())"],
    capture_output=True, text=True, timeout=300)
_t_v = (_t.stdout.strip().split() + ["?"])[0]
_t_ok = _t.returncode == 0 and _t.stdout.strip().endswith("True")
print("torch after chain (fresh probe):", _t.stdout.strip() or _t.stderr.strip()[-200:], flush=True)
if not (_t_v.startswith("2.10.") and _t_ok):
    sys.exit(f"[FATAL] torch unusable after dep chain: version={_t_v} rc={_t.returncode} (need 2.10.x + cuda)")
print("webshop deps ok")
# spacy model: cluster egress can't reach the model CDN — unpack staged tgz.
# (fresh-process probe: the main process may hold a stale numpy that would
# poison spacy.load; the subprocess sees the disk state pip just wrote.)
_sp3 = subprocess.run([sys.executable, "-c", "import spacy; spacy.load('en_core_web_sm')"],
                      capture_output=True, text=True, timeout=300)
if _sp3.returncode != 0:
    import glob
    cand = sorted(glob.glob("/mnt/songzijun/datasets/webshop/_deps/en_core_web_sm-*.tgz"))
    if not cand:
        sys.exit("[FATAL] spacy model en_core_web_sm unavailable and no _deps tgz staged")
    import tarfile
    with tarfile.open(cand[-1]) as tf:
        tf.extractall(SP_DIR)
    _sp3 = subprocess.run([sys.executable, "-c", "import spacy; spacy.load('en_core_web_sm')"],
                          capture_output=True, text=True, timeout=300)
    if _sp3.returncode != 0:
        sys.exit(f"[FATAL] spacy model still unloadable after unpack: {_sp3.stderr.strip()[-300:]}")
    print(f"spacy model installed from {cand[-1]}")
# web_agent_site: editable installs die with the prepare container (vytfr) and
# same-process import after pip -e fails (PEP 660 .pth — e21lh). Unpack the
# pure-Python tree straight into site-packages (r12-proven equivalent).
_chk = subprocess.run([sys.executable, "-c", "import web_agent_site"],
                      capture_output=True, text=True, timeout=300)
if _chk.returncode != 0:
    WS_ROOT = "/mnt/songzijun/datasets/webshop"
    if not os.path.isfile(os.path.join(WS_ROOT, "pyproject.toml")):
        sys.exit(f"[FATAL] prepared webshop tree missing pyproject.toml at {WS_ROOT}")
    import tarfile
    with tarfile.open("/tmp/web_agent_site_src.tar.gz", "w:gz") as tf:
        tf.add(os.path.join(WS_ROOT, "web_agent_site"), arcname="web_agent_site")
    with tarfile.open("/tmp/web_agent_site_src.tar.gz") as tf:
        tf.extractall(SP_DIR)
    _chk = subprocess.run([sys.executable, "-c", "import web_agent_site"],
                          capture_output=True, text=True)
    if _chk.returncode != 0:
        sys.exit(f"[FATAL] web_agent_site still unimportable: {_chk.stderr.strip()[-300:]}")
    print("web_agent_site installed from prepared tree")
# Official init_search_engine resolves indexes relative to BASE_DIR (= the
# installed package dir): <SP>/web_agent_site/../search_engine/indexes. After
# unpacking into site-packages that is <SP>/search_engine — hfenw r6 proved
# every task dies there with a bare FileNotFoundError (bare = Java-side
# LuceneSearcher on a missing dir). Symlink the real 3.4G index tree in.
# Every official data path is BASE_DIR-relative too: utils.py uses
# <BASE_DIR>/../data/* (items_shuffle 5.5G, items_ins_v2 186M, items_human_ins)
# and engine.py uses ../search_engine/indexes. n2bxo r7 proved symlink fix for
# search_engine alone is not enough — bare FileNotFoundError persisted (that
# one was <SP>/data/*). Symlink both package-external trees.
for _name in ("search_engine", "data"):
    _dst = os.path.join(SP_DIR, _name)
    if not os.path.exists(_dst):
        os.symlink(os.path.join("/mnt/songzijun/datasets/webshop", _name), _dst)
        print(f"{_name} symlinked into site-packages")
# JVM for pyserini Lucene search. TRIM 9ixnl lesson: libjvm.so can live
# outside /usr/lib/jvm. Round-8 (21:10) proved the 4tdfb web-terminal image
# ships NO java at all (nothing in /usr or /opt) — fail-loud fired correctly.
# Fix: pip-install jdk4py (full JRE inside the wheel, internal mirror,
# no egress needed) and point JAVA_HOME at its java-runtime. pyjnius 1.9
# (jnius_config.env.UnixJavaLocation) resolves libjvm as
# <JAVA_HOME>/lib/server/libjvm.so — exactly jdk4py's layout. System JVMs
# still win when present (trainverify-class images).
_jvm = None
_java_home = None  # set alongside EVERY _jvm assignment (round-9 NameError)
for _p in ("/usr/lib/jvm/java-21-openjdk-amd64/lib/server/libjvm.so",
           "/usr/lib/jvm/java-17-openjdk-amd64/lib/server/libjvm.so",
           "/usr/lib/jvm/java-11-openjdk-amd64/lib/server/libjvm.so"):
    if os.path.isfile(_p):
        _jvm = _p
        _java_home = os.path.dirname(os.path.dirname(os.path.dirname(_p)))
        break
if not _jvm:
    _f = subprocess.run(["bash", "-c",
        "find /usr /opt -type f -name libjvm.so 2>/dev/null | head -3"],
        capture_output=True, text=True, timeout=120)
    _cands = [x for x in _f.stdout.strip().splitlines() if x.strip()]
    if _cands:
        _jvm = _cands[0]
        _java_home = os.path.dirname(os.path.dirname(os.path.dirname(_jvm)))
# 21:16 postmortem (8th failure): the 4tdfb node ships NO Java at all —
# LuceneSearcher (webshop search engine) cannot start. Stage a JRE from the
# JuiceFS tgz (packed from a working java-21-openjdk node) into /opt.
_JRE_TGZ = "/mnt/songzijun/datasets/webshop/_deps/java-21-openjdk-amd64-runtime.tgz"
import time as _time
if not _jvm and os.path.isfile(_JRE_TGZ):
    import tarfile
    _t0 = _time.time()
    with tarfile.open(_JRE_TGZ) as _tf:
        _tf.extractall("/opt")
    _jvm = "/opt/java-21-openjdk-amd64/lib/server/libjvm.so"
    if os.path.isfile(_jvm):
        _java_home = "/opt/java-21-openjdk-amd64"  # round-9 fix: tgz branch sets BOTH
        print(f"JRE unpacked from staged tgz in {_time.time()-_t0:.0f}s -> {_jvm}", flush=True)
        # 20261125 dev-box postmortem (12:40 chain re-run): the Debian-packaged
        # tgz ships conf/ entries as ABSOLUTE symlinks to /etc/java-21-openjdk/
        # (the packing host's system config dir). On any node WITHOUT that dir
        # the JVM dies at java.security.Security init -> anserini/log4j
        # NoClassDefFoundError -> WebAgentTextEnv import fatal. uhlwm's pod
        # happened to ship system Java so its /usr/lib/jvm branch won first;
        # a bare node hits this. Repair: replace every broken conf symlink
        # with the self-contained jdk4py JRE's real file (installed below when
        # no system JVM exists; guard the import in case it is present).
        # 23:00 postmortem (om0pg/kzdvs r1 failed x5): the OLD repair had two
        # defects on bare nodes (no system Java -> tgz branch): (1) jdk4py is
        # only installed in the no-JVM-at-all branch, so _jdk_conf was None
        # here and every broken symlink was UNLINKED WITHOUT REPLACEMENT —
        # "0 broken links fixed" actually meant "0 replaced"; conf/security/
        # java.security et al. were deleted -> anserini/log4j init fatal ->
        # WebAgentTextEnv import FATAL. (2) the walk only covered conf/, but
        # lib/jvm.cfg, lib/security/default.policy and lib/security/cacerts
        # are equally load-bearing absolute symlinks. The tgz itself has since
        # been REPACKED with real files (see
        # java-21-openjdk-amd64-runtime.REPACK_NOTE.json), so on current data
        # this repair finds zero broken links — it is a safety net and must
        # FAIL LOUD if it ever has unresolved work.
        _nfix = 0
        _ndel = 0
        _jdk4pymod = None
        try:
            import jdk4py as _jdk4pymod
        except ImportError:
            if pip("jdk4py==21.0.13.1", limit=600) == 0:
                try:
                    import jdk4py as _jdk4pymod
                except ImportError:
                    _jdk4pymod = None
        _jdk_root = None
        if _jdk4pymod is not None:
            _jdk_root = os.path.join(os.path.dirname(_jdk4pymod.__file__), "java-runtime")
        _unresolved = []
        for _root, _dirs, _files in os.walk(_java_home):
            for _name in list(_dirs) + list(_files):
                _p = os.path.join(_root, _name)
                if os.path.islink(_p) and not os.path.exists(_p):
                    os.unlink(_p)
                    _ndel += 1
                    if _jdk_root:
                        _rel = os.path.relpath(_p, _java_home)
                        _cand = os.path.join(_jdk_root, _rel)
                        if os.path.isfile(_cand):
                            with open(_cand, "rb") as _fr, open(_p, "wb") as _fw:
                                _fw.write(_fr.read())
                            _nfix += 1
                        elif _rel not in ("docs", "lib/src.zip", "conf/accessibility.properties", "conf/swing.properties", "conf/security/nss.cfg"):
                            _unresolved.append(_rel)
        print(f"JRE symlink repair: {_ndel} broken links found, {_nfix} replaced", flush=True)
        if _unresolved:
            sys.exit(f"[FATAL] JRE repair left load-bearing symlinks unresolved {_unresolved} — JVM would break at anserini/log4j init (om0pg/kzdvs postmortem)")
    else:
        _jvm = None
if not _jvm:
    print("no system JVM — installing jdk4py (piped JRE, internal mirror)", flush=True)
    _jkrc = pip("jdk4py==21.0.13.1", limit=600)
    if _jkrc != 0:
        sys.exit(f"[FATAL] jdk4py install failed rc={_jkrc} — no JVM available for LuceneSearcher")
    import jdk4py as _jdkmod
    _java_home = os.path.join(os.path.dirname(_jdkmod.__file__), "java-runtime")
    _jvm = os.path.join(_java_home, "lib", "server", "libjvm.so")
    if not os.path.isfile(_jvm):
        sys.exit(f"[FATAL] jdk4py installed but libjvm.so missing at {_jvm}")
if _jvm and not _java_home:
    _java_home = os.path.dirname(os.path.dirname(os.path.dirname(_jvm)))
if _jvm:
    # pyjnius resolves via JAVA_HOME (jnius_config.env); JVM_PATH kept as an
    # extra breadcrumb for anything that reads it (TRIM pyserini convention).
    os.environ["JAVA_HOME"] = _java_home
    os.environ.setdefault("JVM_PATH", _jvm)
    _pj = subprocess.run([sys.executable, "-c",
        "from jnius import autoclass; autoclass('java.lang.String'); print('jvm_ok')"],
        capture_output=True, text=True, timeout=120)
    if _pj.returncode == 0 and "jvm_ok" in _pj.stdout:
        print("JAVA_HOME=", os.environ["JAVA_HOME"], "| pyjnius load OK", flush=True)
    else:
        sys.exit(f"[FATAL] libjvm found ({_jvm}) but pyjnius load failed: "
                 f"{(_pj.stderr or _pj.stdout).strip()[-300:]}")
# 22:55 postmortem (round-10, zero_net_signal 16/16 infra): pyserini's
# prebuilt_index_info.py EAGERLY urlopens prebuilt-index metadata at module
# import time; cluster egress is blocked → URLError(timeout) at
# `from pyserini.search.lucene import LuceneSearcher` inside EVERY training
# rank's WebAgentTextEnv import → all 16 episodes infra-failed → mean_r=0.0,
# zero-signal watchdog stopped at step 2 (rc=0, adapter exported but
# zero-gradient). Local-path LuceneSearcher never uses prebuilt metadata —
# make the two lazy loaders fail SOFT offline (records=[]) instead of dying.
import pyserini.prebuilt_index_info as _pii
import re as _re
_pii_path = _pii.__file__
_pii_src = open(_pii_path).read()
if "offline: prebuilt metadata unavailable" not in _pii_src:
    _old1 = """                if url.startswith(('http://', 'https://')):
                    with urlopen(url, timeout=10) as response:
                        records = json.load(response)"""
    _new1 = """                if url.startswith(('http://', 'https://')):
                    try:
                        with urlopen(url, timeout=10) as response:
                            records = json.load(response)
                    except Exception:
                        records = []  # offline: prebuilt metadata unavailable"""
    _old2 = """            if self._url.startswith(('http://', 'https://')):
                with urlopen(self._url, timeout=10) as response:
                    self._info = json.load(response)"""
    _new2 = """            if self._url.startswith(('http://', 'https://')):
                try:
                    with urlopen(self._url, timeout=10) as response:
                        self._info = json.load(response)
                except Exception:
                    self._info = {}  # offline: prebuilt metadata unavailable"""
    _n = 0
    if _old1 in _pii_src:
        _pii_src = _pii_src.replace(_old1, _new1); _n += 1
    if _old2 in _pii_src:
        _pii_src = _pii_src.replace(_old2, _new2); _n += 1
    if _n:
        open(_pii_path, "w").write(_pii_src)
        print(f"pyserini prebuilt_index_info patched offline-safe ({_n} loaders)", flush=True)
    else:
        print("pyserini prebuilt_index_info: no eager-urlopen pattern found (version changed?)", flush=True)
# verify the ACTUAL webshop import chain now works in a fresh process
_vi = subprocess.run([sys.executable, "-c",
    "import web_agent_site.envs.web_agent_text_env as m; print('WebAgentTextEnv import ok')"],
    capture_output=True, text=True, timeout=300,
    env={**os.environ, "JAVA_HOME": _java_home or "", "JVM_PATH": _jvm or ""})
print((_vi.stdout or _vi.stderr[-300:]).strip(), flush=True)
if _vi.returncode != 0:
    sys.exit("[FATAL] WebAgentTextEnv import still broken (rollouts would infra-fail)")
# ============ CANONICAL e2line BLOCK (20261128 spvy7/oowzq) ============
# Placed AFTER the last pip call that can touch triton: the mid-chain
# --ignore-installed big block reinstalls triton==3.6.0 as torch 2.10.0's
# exact-pinned dependency (oowzq proof: shadow removed 12:11:12, 3.6.0 back
# at the same path by 12:17:01). From here on there are NO pip calls, so the
# end state below is what the entry's STAGE 3.5 tripwire will see:
#   - every triton*/tilelang* dir renamed away (EXDEV rmtree fallback)
#   - fresh triton==3.8.0 (fla's Hopper guard allows >=3.7.1)
#   - tilelang unimportable -> fla's dispatcher falls through to TRITON
#     (27B HV=48: every tilelang dies at cuModuleLoadData, legh5/4ddzx/5gpao)
for _sd in sorted(set(_siteh.getsitepackages() + ["/usr/local/lib/python3.12/dist-packages",
                                                  "/usr/lib/python3/dist-packages"])):
    if not _osh.path.isdir(_sd):
        continue
    for _d in sorted(set(_gh.glob(_osh.path.join(_sd, "triton")) +
                         _gh.glob(_osh.path.join(_sd, "triton-[0-9]*")) +
                         _gh.glob(_osh.path.join(_sd, "tilelang")) +
                         _gh.glob(_osh.path.join(_sd, "tilelang-[0-9]*")) +
                         _gh.glob(_osh.path.join(_sd, "triton-*.dist-info")) +
                         _gh.glob(_osh.path.join(_sd, "tilelang-*.dist-info")))):
        if _d.endswith(".rsi_disabled") or not _osh.path.exists(_d):
            continue
        try:
            _osh.rename(_d, _d + ".rsi_disabled")
            print("  shadow-removed:", _d, flush=True)
        except OSError as _e:
            # overlayfs EXDEV on image-lower-layer dirs (yphbb attempt-1):
            # rename fails; pods are fresh per attempt so rmtree is safe.
            _shh.rmtree(_d, ignore_errors=True)
            if _osh.path.exists(_d):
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
# ============ end canonical e2line block ============
# final ABI probe (20261128 spvy7: tilelang DISABLED by design — the old
# `import cuda.bindings.nvrtc, tilelang, fla` probe asserted the exact state
# that kills the 27B backward. Now assert the e2line GREEN state instead:
# cuda.bindings + fla importable, triton >= 3.7.1 wins the import, and
# tilelang ABSENT so fla's dispatcher falls through to its triton backend.)
_vcb = subprocess.run([sys.executable, "-c",
    "import importlib.util, cuda.bindings.nvrtc, triton, fla; "
    "_tl = importlib.util.find_spec('tilelang'); "
    "from packaging.version import Version as _V; "
    "ok = _V(triton.__version__) >= _V('3.7.1') and _tl is None; "
    "print('triton', triton.__version__, 'at', triton.__file__, "
    "'| tilelang_absent', _tl is None, '| verdict', ok); "
    "raise SystemExit(0 if ok else 3)"],
    capture_output=True, text=True, timeout=180)
print(_vcb.stdout.strip() or _vcb.stderr.strip()[-300:], flush=True)
if _vcb.returncode != 0:
    sys.exit("[FATAL] e2line state not reached: need triton>=3.7.1 importable + tilelang absent "
             "(cuda.bindings/fla broken is also caught above)")
print("SPLIT_OK + deps ready", flush=True)
PY
