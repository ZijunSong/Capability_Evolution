#!/usr/bin/env bash
# Formal wrapper (2026-12-08): green-clone payload envelope -> finaltest entry,
# formal semantics. Unlike the smoke canary wrapper, FINALTEST_SMOKE is NOT
# exported -> entry defaults to formal (5 cells x 134 tasks x seeds
# 42/123/2024, campaign eval_round_b1d_finaltest_alfworld9b_20261207).
# Zombie workaround per escalation doc §六·三: keep the proven-green payload
# envelope (adapteval job-name pattern + inert ADAPTEVAL_* ballast + tiny
# inline command); the DESC carries the true final_test semantics. If this
# wedges while the smoke canary is green, retry once with the verbatim
# adapteval DESC before declaring platform-side escalation final.
exec bash /mnt/songzijun/Capability_Evolution/RSI/scripts/entry_round_b1d_finaltest_alfworld9B_8gpu_20261207_r1.sh
