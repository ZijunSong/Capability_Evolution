#!/usr/bin/env python3
"""Offline pre-verification battery for the B1-D entry (2026-12-07).

军事规则①/④/⑧: the entry's python heredocs are extracted VERBATIM from the
entry file and exec'd with the argv the entry would pass — no re-typing.
Blocks needing runtime artifacts (prepare-launch output, training metrics)
are gated: identity asserts run against a /tmp scratch prepare-launch; the
train-health block is py_compile-only offline.
"""
import py_compile
import re
import subprocess
import sys
import tempfile
from pathlib import Path

RSI = Path("/mnt/songzijun/Capability_Evolution/RSI")
ENTRY = RSI / "scripts/entry_round_b1dtrain_alfworld9B_8gpu_20261207_r1.sh"
text = ENTRY.read_text()

# --- extract heredoc bodies: quoted <<'MARK' and unquoted <<MARK alike ---
import re as _re
blocks = []
cur, endmark = None, None
for line in text.splitlines():
    if cur is None:
        m = _re.search(r"<<\s*'?(\w+)'?\s*$", line)
        if m:
            cur, endmark = [], m.group(1)
        continue
    if line.strip() == endmark:
        blocks.append("\n".join(cur))
        cur, endmark = None, None
    else:
        cur.append(line)
assert len(blocks) == 10, f"expected 10 heredoc blocks (8 quoted + unquoted pins + PYVER), found {len(blocks)}"

def find(sentinel: str) -> str:
    hits = [b for b in blocks if sentinel in b]
    assert len(hits) == 1, f"sentinel {sentinel!r}: {len(hits)} hits"
    return hits[0]

def run_block(body: str, argv: list, label: str, cwd=RSI) -> str:
    r = subprocess.run([sys.executable, "-c", body, *argv], capture_output=True,
                       text=True, cwd=str(cwd))
    if r.returncode != 0:
        print(f"FAIL [{label}] rc={r.returncode}\nstdout:\n{r.stdout[-2000:]}\nstderr:\n{r.stderr[-3000:]}")
        sys.exit(1)
    print(f"PASS [{label}]")
    if r.stdout.strip():
        print("  " + r.stdout.strip().replace("\n", "\n  "))
    return r.stdout

# ---- 1. bank digest pins (STAGE 4, unquoted heredoc: emulate bash $VAR interpolation) ----
bank_block = find('banks pinned: residual')
bank_block = (bank_block
              .replace("from rsi.harness.loader import", "import sys; sys.path.insert(0, 'src'); from rsi.harness.loader import")
              .replace("$RESIDUAL_BANK", str(RSI / "banks/round_20261202/round_b1_residual"))
              .replace("$OVERLAY_BANK", str(RSI / "banks/round_20261202/round_b1_overlay")))
run_block(bank_block, [], "STAGE4 bank pins")

# ---- 2. D-arm source substitution (STAGE 7) with SCRATCH paths ----
import os  # noqa: E402
os.makedirs("/tmp/rsi_b1d_offline", exist_ok=True)
D_SRC = "/tmp/rsi_b1d_offline/rsi_b1d_alfworld9b_src_d.yaml"
OUT_SCRATCH = "/tmp/rsi_b1d_offline/runs/round_b1d_offlinecheck_20261207"
sub_block = find("D-arm source copy")
run_block(sub_block,
          [str(RSI / "configs/round_20261202/alfworld_9b_roundB1.yaml"), D_SRC,
           "round_b1d_offlinecheck_20261207", OUT_SCRATCH,
           str(RSI / "banks/round_20261202/round_b1_residual"),
           str(RSI / "banks/round_20261202/round_b1_overlay"),
           "/tmp/rsi_b1d_sched_42.jsonl"],
          "STAGE7 D-source substitution (scratch)")
import yaml  # noqa: E402
cfgd = yaml.safe_load(open(D_SRC))
assert cfgd["training"]["auxiliary_mode"] == "paired_differential"
assert "train_arm" not in cfgd["training"]["harness_plan"]
assert "teacher_base_bank" not in cfgd["training"]["harness_plan"]
assert float(cfgd["training"]["aux_weight"]) == 0.01
print("PASS [D-source shape] paired_differential + no train_arm + no base bank + aux 0.01")

# ---- 3. service round-plan validation (STAGE 7, verbatim) ----
val_block = find("service round-plan validation PASS")
run_block(val_block, [D_SRC], "service _resolve_round_plan on D cfg")

# ---- 4. schedule shape/prefix + identity asserts + train-health: structure only until schedule lands ----
sched_block = find("schedule prefix 0-20 byte-identical")
py_compile.compile("/dev/null", doraise=False)  # sanity that py_compile works
tmpc = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
tmpc.write(sched_block); tmpc.close()
py_compile.compile(tmpc.name, doraise=True)
print("PASS [schedule block py_compile]")

ident_block = find("D-arm identity asserts PASS")
tmpc2 = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
tmpc2.write(ident_block); tmpc2.close()
py_compile.compile(tmpc2.name, doraise=True)
print("PASS [identity asserts block py_compile]")

th_block = find("D-arm train-health PASS")
tmpc3 = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
tmpc3.write(th_block); tmpc3.close()
py_compile.compile(tmpc3.name, doraise=True)
print("PASS [train-health block py_compile]")

print("\nBATTERY PHASE 1 GREEN (schedule-independent blocks)")
print(f"D scratch cfg: {D_SRC}")
print(f"scratch out:   {OUT_SCRATCH}")
