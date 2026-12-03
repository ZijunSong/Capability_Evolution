"""Round-plan support package (plan 2026-12-02 §2/§4/§7/§8).

- ``panels``    — freeze search_dev / probe_dev / decision_dev from the
                  frozen split (stratified, group-intact, overlap-excluded).
- ``schedule``  — export the 42-global-batch episode_schedule.jsonl.
- ``manifest``  — cross-round pair_manifest.json identity lock.
- ``probe``     — pre-decision behavior probe (plain/guided first proposals).
- ``shadow``    — §8 bank shadow replay on frozen prefixes + heatmap matrix.
"""
