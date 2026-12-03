#!/usr/bin/env python3
"""Merge the T3am webshop LoRA adapter into the Qwen3.5-27B base weights.

27B trained-eval variant (2026-11-29): derived from the 9B script byte-for-byte
except the path/identity constants below. Same gates, same math, same manifest
protocol.

Produces a standard HF directory so the trained-model eval runs at full
throughput (no runtime LoRA injection).  Geometry MUST match the training
run: rank=32, alpha=64 (service.py defaults; the adapter tensor shapes
confirm rank 32).  Merge math mirrors rsi.training.lora.merge_lora_:
    base.weight += (A @ B) * (alpha / rank)
with the accumulation done in fp32 and a single rounding back to bf16.

r1 (2026-11-26): max|logit diff| <= 1e-3 gate — an FP32-grade threshold
wrongly applied to a bf16 merge — failed at 5.3e-01.
r2 (2026-11-26): three-measurement protocol revealed the truth:
  A.determinism = 0.0   (harness exact)
  B.signal      = 5.125 (base vs trained — the thing being measured)
  C.merge_error = 0.250 (4.9% of B — small, but argmax agree 97.87% < 99%)
The residual is INHERENT double-rounding: runtime-LoRA adds the low-rank
term to the OUTPUT (x@A@B in bf16 with per-step rounding), the merged
weight adds delta to the WEIGHT then rounds once — the two bf16 orders can
never agree bit-exactly.  r3 therefore moves the correctness proof to the
weight level (where it CAN be exact) and demotes the end-to-end numbers to
quantified evidence with a loose tripwire:

  HARD GATE 1 (fold exactness): for every wrapped module, saved merged
     weight == round_bf16(W_base_fp32 + (A@B)*scale_fp32) within 0.8%
     relative — one bf16 ulp (2^-7 = 0.78% max), covering both the single
     mandatory rounding and GPU-vs-CPU fp32 summation order at rounding
     boundaries.  r7 (qcqwr) proved 0.25% was wrong: worst ratio came out
     exactly 0.391/0.25 = 1.556, i.e. legitimate single-rounding values.
     Verified on the SAVED artifact on CPU, tensor by tensor — also catches
     save/copy corruption.  Informational: fraction of elements within the
     pure-rounding 0.4% band (expect ~100%).
  HARD GATE 2 (determinism): same-model twice -> 0.
  HARD GATE 3 (end-to-end smallness): C <= max(0.5, 10% of B).
  TRIPWIRE: argmax agreement >= 90% (a wrong transpose/scale collapses
     this to ~0%; near-tie flips from bf16 order sit at ~98%).
  INFORMATIONAL: greedy-generation first-divergence position.

27B budget redesign (2026-11-29 r1 postmortem, job yyksi): the 9B-shaped flow
cannot run for 27B —
  (a) DISK: base staging (52G) + merged output (52G) co-resident on pod /tmp
      hit ENOSPC at save_pretrained (os error 28) after the whole fold ran.
  (b) GPU: the 9B e2e stage loads THREE 27B models simultaneously on one
      80G card (~156G) — impossible.
Redesign keeps every gate and the identical evidence semantics, but all
logit/generation references are CAPTURED from ONE model instance BEFORE the
fold (pure base first, then base+runtime-LoRA — bit-identical to a fresh
reload of the same weights), the pristine base state dict is held in RAM
(52G, pod budget 224G) so the /tmp base staging can be FREED before the
merged save, and the e2e stage reloads only the saved merged artifact and
compares on CPU.  JFS round-trips: one 52G write at the end; base reads all
local until the staging is freed.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time

RSI_ROOT = "/mnt/songzijun/Capability_Evolution/RSI"
BASE_SRC = "/mnt/songzijun/models/Qwen3.5-27B"
# 2026-12-01: env-parameterized so the Only-RL ablation merge reuses this
# proven script verbatim (defaults = the original t3am formal paths).
ADAPTER = os.environ.get(
    "RSI_MERGE_ADAPTER",
    "/mnt/songzijun/Capability_Evolution/RSI/runs/harnessopd_adv_webshop_27b_s17_t3am_1ep/train/export/adapter.pt",
)
OUT_DIR = os.environ.get(
    "RSI_MERGE_OUT",
    "/mnt/songzijun/models/Qwen3.5-27B-t3am-webshop-merged",
)
# Provenance metadata: the adapter identity the manifest must claim.  The
# merge script hard-fails at load time if the loaded adapter's computed
# adapter_digest differs from this value, so the manifest claim is verified,
# not asserted.
ADAPTER_DIGEST_EXPECTED = os.environ.get(
    "RSI_MERGE_ADAPTER_DIGEST",
    "49e327afab7a96c76e9ad0e456bee94715bce1622f6eda668a2e58cc8bfe48a6",
)
TRAIN_RUN_LABEL = os.environ.get(
    "RSI_MERGE_TRAIN_RUN",
    "harnessopd_adv_webshop_27b_s17_t3am_1ep step_0143 (1 epoch, 142 opt steps)",
)
POLICY_ID_LABEL = os.environ.get(
    "RSI_MERGE_POLICY_ID",
    "5cddb453d80a3eb1783c69ff054104d2f78f4b5f30a777c9ba06b3997ad91e79",
)
LOCAL_BASE = "/tmp/rsi_merge_base/Qwen3.5-27B"
LOCAL_OUT = "/tmp/rsi_merge_out/Qwen3.5-27B-t3am-webshop-merged"

RANK, ALPHA = 32, 64.0
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "in_proj_qkv")


def step(msg: str) -> None:
    print(f"=== [{time.strftime('%m-%d %H:%M:%S')}] {msg} ===", flush=True)


def base_path() -> str:
    # r2 (2026-11-29): ALWAYS the JuiceFS source.  yyksi r1 proved pod-local
    # base staging cannot coexist with anything else: the first run died
    # staging+save (52+52G), and retry-1 died at save EVEN AFTER the staging
    # was rm-ed — transformers' safetensors mmaps keep the deleted blocks
    # alive until `del model`, so the space never came back.  Base now comes
    # straight from JuiceFS (mmaps on JFS are harmless), and the merged
    # output is the ONLY large local artifact, with an ENOSPC fallback to
    # writing it directly to JuiceFS.
    return BASE_SRC


def main() -> int:
    step("merge: load base model (bf16) on cuda:0")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rsi.training.lora import LoRAConfig, apply_lora, load_lora_state_dict

    if not torch.cuda.is_available():
        sys.exit("[FATAL] merge needs cuda")
    torch.cuda.set_device(0)

    # r2 disk hygiene: any pod-local base staging (r1-era entries stage it
    # before the failover/owner call) is dead weight AND an ENOSPC trap —
    # remove it up front; base_path() reads JuiceFS only.
    shutil.rmtree("/tmp/rsi_merge_base", ignore_errors=True)
    t_, u_, f_ = shutil.disk_usage("/tmp")
    print(f"/tmp disk: total={t_/2**30:.1f}G used={u_/2**30:.1f}G free={f_/2**30:.1f}G", flush=True)
    if os.path.isfile(os.path.join(OUT_DIR, "DONE")):
        step("DONE already present on JuiceFS — nothing to merge")
        return 0

    # r3 keepalive: qgyku/lhvik/yyksi-2 all vanished during long SILENT
    # phases (2h wait / 2.5h wait / 54min staging).  A daemon thread printing
    # every 60s keeps the job log alive through JFS loads / save / copy.
    import threading

    _t0 = time.time()

    def _keepalive() -> None:
        while True:
            time.sleep(60)
            try:
                _, _u, _f = shutil.disk_usage("/tmp")
                print(f"[keepalive] merge alive {int(time.time() - _t0)}s /tmp free={_f / 2**30:.1f}G", flush=True)
            except Exception:
                print("[keepalive] merge alive", flush=True)

    threading.Thread(target=_keepalive, daemon=True).start()

    tok = AutoTokenizer.from_pretrained(base_path())
    model = AutoModelForCausalLM.from_pretrained(base_path(), dtype=torch.bfloat16, device_map={"": 0})
    model.eval()

    prompts = [
        "I want to buy a laptop bag under $50. [SEP] You are a web shopping agent.",
        'search["white keyboard mechanical"]',
        'click[button_search] then buy the first item with rating > 4',
        "The quick brown fox jumps over the lazy dog and then",
    ]

    # r1 redesign: capture all equivalence references from THIS instance before
    # the fold — pure base now, base+runtime-LoRA right after the adapter load.
    def _captured(m):
        logits_l, gen_l, plens = [], [], []
        with torch.no_grad():
            for p in prompts:
                ids = tok(p, return_tensors="pt").input_ids.cuda()
                plens.append(int(ids.shape[1]))
                logits_l.append(m(ids).logits.float().cpu())
                gen_l.append(m.generate(ids, max_new_tokens=32, do_sample=False,
                                        pad_token_id=tok.eos_token_id or 0).cpu())
        return logits_l, gen_l, plens

    step("capture PURE-BASE logits + greedy gen (pre-adapter)")
    base_logits, base_gen, _plens_base = _captured(model)

    step("apply LoRA wrappers (r=32 alpha=64) + strict adapter load")
    lora_cfg = LoRAConfig(rank=RANK, alpha=ALPHA, target_suffixes=TARGETS)
    replaced = apply_lora(model, lora_cfg)
    state = torch.load(ADAPTER, map_location="cpu", weights_only=False)
    # 2026-12-01: runtime identity gate — the adapter we merge must BE the
    # adapter the manifest will claim (state-dict content digest, same
    # caliber as training export / checkpoint chain).
    from rsi.training.lora import adapter_digest as _adigest

    _loaded_digest = _adigest(state)
    if _loaded_digest != ADAPTER_DIGEST_EXPECTED:
        sys.exit(
            f"[FATAL] adapter identity mismatch: loaded digest {_loaded_digest[:16]} "
            f"!= expected {ADAPTER_DIGEST_EXPECTED[:16]} ({ADAPTER})"
        )
    print(f"[identity] adapter_digest verified: {_loaded_digest[:16]}", flush=True)
    load_lora_state_dict(model, state, strict=True)
    matched = sum(1 for k in state if k.endswith(".lora_A"))
    n_nonzero_b = sum(1 for k in state if k.endswith(".lora_B") and float(state[k].abs().sum()) > 0)
    print(f"wrapped={len(replaced)} matched={matched} keys={len(state)} nonzero_lora_B={n_nonzero_b}", flush=True)
    if matched == 0 or n_nonzero_b < matched // 2:
        sys.exit(f"[FATAL] adapter looks wrong: matched={matched} nonzero_B={n_nonzero_b}")

    step("capture BASE+RUNTIME-LORA logits + greedy gen (pre-fold, = fresh runtime-LoRA reload)")
    lora_logits, lora_gen, _plens_lora = _captured(model)

    step("merge_lora_ (fold A@B*scale into base weights; fp32 accumulate, one bf16 rounding)")
    from rsi.training.lora import merge_lora_

    wrapped_weights = []
    for _name, module in model.named_modules():
        if type(module).__name__ == "LoRALinear":
            w = module.base.weight
            if w.dtype == torch.bfloat16:
                w.data = w.data.float()
                wrapped_weights.append(w)
    merge_lora_(model)
    for w in wrapped_weights:
        w.data = w.data.to(torch.bfloat16)

    # r1 redesign: hold the pristine base state dict in RAM (52G; pod budget
    # 224G) BEFORE freeing the /tmp staging — afterwards base_path() falls
    # back to the JuiceFS BASE_SRC, so nothing later needs the local copy.
    step("load pristine base state dict to RAM (Gate 1 reference)")
    from safetensors.torch import load_file as _st_load
    import glob as _glob

    base_sd = {}
    for f in sorted(_glob.glob(os.path.join(base_path(), "*.safetensors"))):
        base_sd.update(_st_load(f))
    print(f"base_sd tensors={len(base_sd)} (read from JuiceFS; no local base staging)", flush=True)

    # r2: the merged output is the only large local artifact.  yyksi r1
    # postmortem: even with the base staging rm-ed first, the local save
    # ENOSPCed — transformers' safetensors mmaps keep the deleted base's
    # blocks alive until `del model`.  Try local (fast); on ANY serialization
    # I/O failure fall back to writing straight to JuiceFS (fuse, slower,
    # zero local footprint).  A genuine bug re-fails on JuiceFS and surfaces.
    merged_dir = LOCAL_OUT
    try:
        step("save merged HF dir to /tmp (fallback: direct JuiceFS write on failure)")
        os.makedirs("/tmp/rsi_merge_out", exist_ok=True)
        if os.path.isdir(LOCAL_OUT):
            shutil.rmtree(LOCAL_OUT)
        model.save_pretrained(LOCAL_OUT, safe_serialization=True)
        tok.save_pretrained(LOCAL_OUT)
    except Exception as e:  # SafetensorError/OSError: disk-full class
        step(f"local save failed ({type(e).__name__}: {e}); FALLBACK: save to JuiceFS OUT_DIR")
        shutil.rmtree(LOCAL_OUT, ignore_errors=True)
        merged_dir = OUT_DIR
        os.makedirs(OUT_DIR, exist_ok=True)
        model.save_pretrained(OUT_DIR, safe_serialization=True)
        tok.save_pretrained(OUT_DIR)
    del model
    torch.cuda.empty_cache()

    # ---------- HARD GATE 1: fold exactness on the SAVED artifact ----------
    # base_sd is the RAM-held pristine copy; merged shards are read fresh from
    # the SAVED artifact (catches save/copy corruption, per the r3 protocol).
    step("HARD GATE 1: weight-level fold exactness (saved merged vs base+delta, CPU, tensor-by-tensor)")
    from transformers.models.qwen3_5 import modeling_qwen3_5 as _qmod  # noqa: F401 (geometry sanity)

    merged_sd_files = sorted(_glob.glob(os.path.join(merged_dir, "*.safetensors")))
    if not merged_sd_files:
        sys.exit("[FATAL] safetensors shards missing")
    merged_sd = {}
    for f in merged_sd_files:
        merged_sd.update(_st_load(f))

    # r4 postmortem (bynfd): checkpoint keys carry an extra segment vs runtime
    # module names — disk: model.language_model.layers.N.linear_attn.in_proj_qkv,
    # runtime/adapter: model.layers.N.linear_attn.in_proj_qkv (HF remaps on
    # load).  Normalize the disk naming to runtime naming before any lookup,
    # otherwise every adapter-derived name misses on both sides.
    def _norm(sd):
        out = {}
        for k, v in sd.items():
            if k.startswith("model.language_model."):
                out["model." + k[len("model.language_model."):]] = v
            else:
                out[k] = v
        return out

    n_rebase = sum(1 for k in base_sd if k.startswith("model.language_model."))
    base_sd = _norm(base_sd)
    merged_sd = _norm(merged_sd)
    print(f"checkpoint key normalization: {n_rebase} base keys remapped language_model->model", flush=True)

    def _suffix_names(sd):
        names = []
        for k in sd:
            if k.endswith(".weight") and any(k[: -len(".weight")].endswith(s) for s in TARGETS):
                names.append(k[: -len(".weight")])
        return sorted(names)

    # r3 postmortem (n7rvt): the BASE checkpoint holds 84 suffix-matching
    # Linear weights but the adapter wraps only 80 — the extra 4 are modules
    # outside the trained geometry (untouched by training, must be unchanged).
    # Name-set equality between base and merged is therefore WRONG as a gate.
    # The authoritative wrapped set = the adapter's own module names (strict
    # load already proved these exactly match the runtime-wrapped modules).
    wrapped_names = sorted({k[: -len(".lora_A")] for k in state if k.endswith(".lora_A")})
    base_suffix = set(_suffix_names(base_sd))
    merged_suffix = set(_suffix_names(merged_sd))
    missing_in_base = [n for n in wrapped_names if n not in base_suffix]
    missing_in_merged = [n for n in wrapped_names if n not in merged_suffix]
    if missing_in_base or missing_in_merged:
        sys.exit(
            f"[FATAL] adapter geometry vs checkpoint mismatch: "
            f"missing_in_base={missing_in_base[:4]} missing_in_merged={missing_in_merged[:4]}"
        )
    extra_base = sorted(base_suffix - set(wrapped_names))
    extra_merged = sorted(merged_suffix - set(wrapped_names))
    print(
        f"wrapped={len(wrapped_names)} (adapter-derived); base suffix modules={len(base_suffix)}, "
        f"merged suffix modules={len(merged_suffix)}, non-adapter extras base={len(extra_base)} "
        f"merged={len(extra_merged)}: {extra_base[:6]}",
        flush=True,
    )
    # r5 postmortem (c5vs9): the base-only extras are the MTP auxiliary head
    # (mtp.layers.0.self_attn.{q,k,v,o}_proj) — disk-checkpoint-only, absent
    # from the loaded inference model, so "must exist on both sides" is wrong.
    # Both-sides extras must be byte-identical; single-side auxiliary keys are
    # informational only (the merged model legitimately omits them).
    both = sorted(set(extra_base) & set(extra_merged))
    for n in both:
        if not torch.equal(base_sd[f"{n}.weight"], merged_sd[f"{n}.weight"]):
            sys.exit(f"[FATAL] non-adapter module {n} changed during merge (must be untouched)")
    if extra_base or extra_merged:
        print(
            f"non-adapter extras: both-sides verified byte-identical = {both}; "
            f"base-only (aux head, absent from inference model) = {sorted(set(extra_base) - set(extra_merged))}; "
            f"merged-only = {sorted(set(extra_merged) - set(extra_base))}",
            flush=True,
        )
    worst = 0.0
    checked = 0
    band_fracs = []
    for name in wrapped_names:
        w_b = base_sd[f"{name}.weight"].float()
        w_m = merged_sd[f"{name}.weight"].float()
        a = state[f"{name}.lora_A"].float()
        b = state[f"{name}.lora_B"].float()
        # r6 postmortem (redim): A@B has shape (in_features, out_features)
        # while nn.Linear weight layout is (out_features, in_features) —
        # the delta must be transposed (merge_lora_ does `weight += delta.t()`).
        # Fused in_proj_qkv (8192, 4096) vs A(4096,32)@B(32,8192)=(4096,8192)
        # made the shape mismatch loud; plain q_proj-style square matrices
        # would have broadcast-silently, so assert shape explicitly.
        delta = (a @ b) * (ALPHA / RANK)
        if delta.shape != tuple(reversed(tuple(w_b.shape))):
            sys.exit(
                f"[FATAL] delta/weight layout mismatch at {name}: "
                f"A@B {tuple(delta.shape)} vs weight {tuple(w_b.shape)}^T"
            )
        expected = w_b + delta.t()
        diff = (w_m - expected).abs()
        # r7 postmortem (qcqwr): one bf16 rounding = 2^-7 = 0.78% max relative
        # (7 explicit mantissa bits + implicit).  0.25% was 2^-9-grade — the
        # gate flagged exactly the legal roundings (worst ratio 1.556 =
        # 0.391/0.25).  Gate = one ulp 0.8%; also report the fraction inside
        # the pure-rounding 0.4% band as informational.
        tol = 0.008 * expected.abs().clamp_min(1e-6)
        round_band = 0.004 * expected.abs().clamp_min(1e-6)
        viol = int((diff > tol).sum())
        in_band = int((diff <= round_band).sum())
        n_elem = diff.numel()
        band_frac = in_band / max(1, n_elem)
        worst = max(worst, float((diff / tol.clamp_min(1e-8)).max()) if viol else 0.0)
        band_fracs.append(band_frac)
        if viol:
            sys.exit(
                f"[FATAL] fold exactness FAILED at {name}: {viol}/{n_elem} elements beyond one-bf16-ulp "
                f"tolerance 0.8% (worst ratio {float((diff / tol.clamp_min(1e-8)).max()):.3f}) — "
                "transposition/scale bug, not rounding"
            )
        checked += 1
        del w_b, w_m, a, b, delta, expected, diff, tol, round_band
    print(
        f"fold exactness OK: {checked} modules, 0 violations beyond one bf16 ulp (0.8%); "
        f"pure-rounding-band fraction min/mean = {min(band_fracs):.4f}/{sum(band_fracs)/len(band_fracs):.4f}",
        flush=True,
    )
    del base_sd, merged_sd

    # ---------- end-to-end: fresh merged reload vs pre-fold captures ----------
    # r1 redesign (single-GPU budget): only the SAVED merged artifact is
    # reloaded here — validating the saved bytes end-to-end.  The pure-base
    # and base+runtime-LoRA references were captured BEFORE the fold from the
    # same weights (bit-identical to a fresh reload; the determinism gate
    # below still proves the reload itself is stable).  All comparisons run
    # on CPU tensors.
    step("end-to-end: fresh merged reload vs pre-fold base / base+runtime-LoRA captures")
    model_m = AutoModelForCausalLM.from_pretrained(merged_dir, dtype=torch.bfloat16, device_map={"": 0})
    model_m.eval()

    merged_logits, merged_gen = [], []
    det_noise = 0.0
    with torch.no_grad():
        for p in prompts:
            ids = tok(p, return_tensors="pt").input_ids.cuda()
            l1 = model_m(ids).logits.float()
            l2 = model_m(ids).logits.float()  # A. determinism
            det_noise = max(det_noise, float((l1 - l2).abs().max()))
            merged_logits.append(l1.cpu())
            merged_gen.append(model_m.generate(ids, max_new_tokens=32, do_sample=False,
                                               pad_token_id=tok.eos_token_id or 0).cpu())
    del model_m
    torch.cuda.empty_cache()

    signal = 0.0
    merge_diff = 0.0
    argmax_mismatch = 0
    argmax_total = 0
    gen_diverge = []
    for i in range(len(prompts)):
        l_m = merged_logits[i]
        l_lora = lora_logits[i]
        merge_diff = max(merge_diff, float((l_m - l_lora).abs().max()))
        am1, am2 = l_m.argmax(-1), l_lora.argmax(-1)
        argmax_total += am1.numel()
        argmax_mismatch += int((am1 != am2).sum())
        signal = max(signal, float((base_logits[i] - l_lora).abs().max()))
        # informational: greedy generation divergence (merged vs runtime-LoRA)
        g_m, g_l = merged_gen[i], lora_gen[i]
        plen = _plens_lora[i]
        n = min(g_m.shape[1], g_l.shape[1])
        div = next((j for j in range(plen, n) if not torch.equal(g_m[0, j], g_l[0, j])), None)
        gen_diverge.append("identical" if div is None else f"diverges@+{div - plen}")
    argmax_agree = 1 - argmax_mismatch / max(1, argmax_total)
    print(
        f"[equiv] A.determinism={det_noise:.3e}  B.signal={signal:.3e}  C.merge_error={merge_diff:.3e}  "
        f"argmax_agree={argmax_agree:.5f}  greedy_gen={gen_diverge}",
        flush=True,
    )

    gate = max(0.5, 0.10 * signal)
    if det_noise > 1e-6:
        sys.exit(f"[FATAL] determinism broken: {det_noise:.3e}")
    if merge_diff > gate:
        sys.exit(f"[FATAL] merge_error {merge_diff:.3e} > gate {gate:.3e} (signal={signal:.3e})")
    if argmax_agree < 0.90:
        sys.exit(
            f"[FATAL] argmax tripwire: agreement {argmax_agree:.5f} < 0.90 — fold likely wrong "
            "(a correct bf16 merge sits ~97-99%)"
        )
    step("all gates passed; write manifest + copy to JuiceFS")
    import hashlib

    meta = {
        "base_model": BASE_SRC,
        "adapter": ADAPTER,
        "adapter_digest_expected": ADAPTER_DIGEST_EXPECTED,
        "rank": RANK,
        "alpha": ALPHA,
        "merge": "rsi.training.lora.merge_lora_ math; fp32 accumulate, single bf16 rounding",
        "equivalence": {
            "protocol": "r3_weight_exact+e2e",
            "fold_exact_modules": checked,
            "fold_exact_violations": 0,
            "determinism_noise": det_noise,
            "signal_base_vs_lora": signal,
            "merge_error_vs_runtime_lora": merge_diff,
            "gate": gate,
            "argmax_agreement": argmax_agree,
            "greedy_generation": gen_diverge,
        },
        "prompts": prompts,
        "train_run": TRAIN_RUN_LABEL,
        "policy_id": POLICY_ID_LABEL,
    }
    with open(os.path.join(merged_dir, "MERGE_MANIFEST.json"), "w") as f:
        json.dump(meta, f, indent=1)
    if merged_dir == LOCAL_OUT:
        os.makedirs(OUT_DIR, exist_ok=True)
        for root, _dirs, files in os.walk(LOCAL_OUT):
            rel = os.path.relpath(root, LOCAL_OUT)
            dst_root = OUT_DIR if rel == "." else os.path.join(OUT_DIR, rel)
            os.makedirs(dst_root, exist_ok=True)
            for fn in files:
                src = os.path.join(root, fn)
                dst = os.path.join(dst_root, fn)
                for attempt in range(3):
                    shutil.copy2(src, dst)
                    s1, s2 = os.path.getsize(src), os.path.getsize(dst)
                    if s1 == s2 and s1 > 0:
                        break
                    print(f"retry {fn}: {s1} vs {s2}", flush=True)
                else:
                    sys.exit(f"[FATAL] JuiceFS copy failed for {fn}")
    else:
        step("merged dir already written to JuiceFS — no copy needed")
    with open(os.path.join(OUT_DIR, "DONE"), "w") as f:
        f.write("ok\n")
    step("MERGE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
