#!/usr/bin/env python3
"""Merge the Only-OPD step_0010 webshop LoRA adapter into the Qwen3.5-9B base
weights (ablation curve-point variant of merge_t3am_webshop_adapter.py — the
mid-decay checkpoint of the watchdog-stopped Only-OPD run; all r1-r7 merge
gates unchanged).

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
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time

RSI_ROOT = "/mnt/songzijun/Capability_Evolution/RSI"
BASE_SRC = "/mnt/songzijun/models/Qwen3.5-9B"
ADAPTER = "/mnt/songzijun/Capability_Evolution/RSI/runs/harnessopd_adv_webshop_v1_s17_t3am_1ep_onlyopd/train/step_0010/adapter.pt"
OUT_DIR = "/mnt/songzijun/models/Qwen3.5-9B-onlyopd-s10-webshop-merged"
LOCAL_BASE = "/tmp/rsi_merge_base/Qwen3.5-9B"
LOCAL_OUT = "/tmp/rsi_merge_out/Qwen3.5-9B-onlyopd-s10-webshop-merged"

RANK, ALPHA = 32, 64.0
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "in_proj_qkv")


def step(msg: str) -> None:
    print(f"=== [{time.strftime('%m-%d %H:%M:%S')}] {msg} ===", flush=True)


def base_path() -> str:
    return LOCAL_BASE if os.path.isfile(f"{LOCAL_BASE}/config.json") else BASE_SRC


EXPECTED_ADAPTER_SHA256 = "6dc0cd5043f5e869fc5769b32da05c6f225cce9f40c44a8128d6323e843bd820"


def main() -> int:
    import hashlib
    _sha = hashlib.sha256(open(ADAPTER, "rb").read()).hexdigest()
    if _sha != EXPECTED_ADAPTER_SHA256:
        sys.exit(f"[FATAL] adapter digest mismatch: got {_sha} expected {EXPECTED_ADAPTER_SHA256} "
                 f"— refusing to merge the wrong file ({ADAPTER})")
    print(f"adapter sha256 verified: {_sha[:16]}...", flush=True)
    step("merge: load base model (bf16) on cuda:0")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rsi.training.lora import LoRAConfig, apply_lora, load_lora_state_dict

    if not torch.cuda.is_available():
        sys.exit("[FATAL] merge needs cuda")
    torch.cuda.set_device(0)

    tok = AutoTokenizer.from_pretrained(base_path())
    model = AutoModelForCausalLM.from_pretrained(base_path(), dtype=torch.bfloat16, device_map={"": 0})
    model.eval()

    step("apply LoRA wrappers (r=32 alpha=64) + strict adapter load")
    lora_cfg = LoRAConfig(rank=RANK, alpha=ALPHA, target_suffixes=TARGETS)
    replaced = apply_lora(model, lora_cfg)
    state = torch.load(ADAPTER, map_location="cpu", weights_only=False)
    load_lora_state_dict(model, state, strict=True)
    matched = sum(1 for k in state if k.endswith(".lora_A"))
    n_nonzero_b = sum(1 for k in state if k.endswith(".lora_B") and float(state[k].abs().sum()) > 0)
    print(f"wrapped={len(replaced)} matched={matched} keys={len(state)} nonzero_lora_B={n_nonzero_b}", flush=True)
    if matched == 0 or n_nonzero_b < matched // 2:
        sys.exit(f"[FATAL] adapter looks wrong: matched={matched} nonzero_B={n_nonzero_b}")

    prompts = [
        "I want to buy a laptop bag under $50. [SEP] You are a web shopping agent.",
        'search["white keyboard mechanical"]',
        'click[button_search] then buy the first item with rating > 4',
        "The quick brown fox jumps over the lazy dog and then",
    ]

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

    step("save merged HF dir to /tmp")
    os.makedirs("/tmp/rsi_merge_out", exist_ok=True)
    if os.path.isdir(LOCAL_OUT):
        shutil.rmtree(LOCAL_OUT)
    model.save_pretrained(LOCAL_OUT, safe_serialization=True)
    tok.save_pretrained(LOCAL_OUT)
    del model
    torch.cuda.empty_cache()

    # ---------- HARD GATE 1: fold exactness on the SAVED artifact ----------
    step("HARD GATE 1: weight-level fold exactness (saved merged vs base+delta, CPU, tensor-by-tensor)")
    from safetensors.torch import load_file as _st_load
    import glob as _glob
    from transformers.models.qwen3_5 import modeling_qwen3_5 as _qmod  # noqa: F401 (geometry sanity)

    base_sd_files = sorted(_glob.glob(os.path.join(base_path(), "*.safetensors")))
    merged_sd_files = sorted(_glob.glob(os.path.join(LOCAL_OUT, "*.safetensors")))
    if not base_sd_files or not merged_sd_files:
        sys.exit("[FATAL] safetensors shards missing")
    base_sd = {}
    for f in base_sd_files:
        base_sd.update(_st_load(f))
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

    # ---------- end-to-end: merged-vs-runtime-LoRA (reloaded from disk) ----------
    step("end-to-end: fresh merged reload vs fresh base + runtime LoRA")
    model_m = AutoModelForCausalLM.from_pretrained(LOCAL_OUT, dtype=torch.bfloat16, device_map={"": 0})
    model_m.eval()
    model_l = AutoModelForCausalLM.from_pretrained(base_path(), dtype=torch.bfloat16, device_map={"": 0})
    lora_cfg2 = LoRAConfig(rank=RANK, alpha=ALPHA, target_suffixes=TARGETS)
    apply_lora(model_l, lora_cfg2)
    state2 = torch.load(ADAPTER, map_location="cpu", weights_only=False)
    load_lora_state_dict(model_l, state2, strict=True)
    model_l.eval()
    base_model = AutoModelForCausalLM.from_pretrained(base_path(), dtype=torch.bfloat16, device_map={"": 0})
    base_model.eval()

    def logits_of(m, ids):
        with torch.no_grad():
            return m(ids).logits.float()

    det_noise = 0.0
    signal = 0.0
    merge_diff = 0.0
    argmax_mismatch = 0
    argmax_total = 0
    gen_diverge = []
    with torch.no_grad():
        for p in prompts:
            ids = tok(p, return_tensors="pt").input_ids.cuda()
            l1 = logits_of(model_m, ids)
            l2 = logits_of(model_m, ids)  # A. determinism
            det_noise = max(det_noise, float((l1 - l2).abs().max()))
            l_lora = logits_of(model_l, ids)
            merge_diff = max(merge_diff, float((l1 - l_lora).abs().max()))
            am1, am2 = l1.argmax(-1), l_lora.argmax(-1)
            argmax_total += am1.numel()
            argmax_mismatch += int((am1 != am2).sum())
            l_base = logits_of(base_model, ids)
            signal = max(signal, float((l_base - l_lora).abs().max()))
            # informational: greedy generation divergence
            g_m = model_m.generate(ids, max_new_tokens=32, do_sample=False,
                                   pad_token_id=tok.eos_token_id or 0)
            g_l = model_l.generate(ids, max_new_tokens=32, do_sample=False,
                                   pad_token_id=tok.eos_token_id or 0)
            n = min(g_m.shape[1], g_l.shape[1])
            div = next((i for i in range(ids.shape[1], n) if not torch.equal(g_m[0, i], g_l[0, i])), None)
            gen_diverge.append("identical" if div is None else f"diverges@+{div - ids.shape[1]}")
    argmax_agree = 1 - argmax_mismatch / max(1, argmax_total)
    print(
        f"[equiv] A.determinism={det_noise:.3e}  B.signal={signal:.3e}  C.merge_error={merge_diff:.3e}  "
        f"argmax_agree={argmax_agree:.5f}  greedy_gen={gen_diverge}",
        flush=True,
    )
    del model_m, model_l, base_model
    torch.cuda.empty_cache()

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
        "adapter_digest_expected": EXPECTED_ADAPTER_SHA256,
        "adapter_digest_verified": True,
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
        "train_run": "harnessopd_adv_webshop_v1_s17_t3am_1ep_onlyopd step_0010 "
                     "(mid-decay curve point; run watchdog-stopped at step 20/142, "
                     "outcome_advantage=zero gap-only ablation)",
        "policy_id": None,
        "checkpoint_model_digest": "e113fcac53f3c4c210aba864ab17666d61822b0adbbe251d33d6c3a1dc432df6",
        "checkpoint_json": "runs/harnessopd_adv_webshop_v1_s17_t3am_1ep_onlyopd/train/step_0010/checkpoint.json",
    }
    with open(os.path.join(LOCAL_OUT, "MERGE_MANIFEST.json"), "w") as f:
        json.dump(meta, f, indent=1)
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
    with open(os.path.join(OUT_DIR, "DONE"), "w") as f:
        f.write("ok\n")
    step("MERGE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
