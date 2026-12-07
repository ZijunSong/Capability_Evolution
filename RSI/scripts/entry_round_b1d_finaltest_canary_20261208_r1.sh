#!/usr/bin/env bash
# Canary wrapper (2026-12-08): green vhj2k payload shape -> finaltest entry.
# 5 zombie strikes eliminated every payload dimension EXCEPT the specific
# string combination of the finaltest submit (jobName/env keys/desc/command).
# This canary clones the green adapteval-smoke payload and swaps ONLY the
# command for this tiny wrapper. If green -> poison is in the finaltest
# submit's strings; if wedge -> platform-side, escalation doc is airtight.
export FINALTEST_SMOKE=1
exec bash /mnt/songzijun/Capability_Evolution/RSI/scripts/entry_round_b1d_finaltest_alfworld9B_8gpu_20261207_r1.sh
