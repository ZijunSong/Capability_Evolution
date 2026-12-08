#!/usr/bin/env python3
"""Render the round-B2 §8 harness version map (UMAP trajectory + report).

Input: the §8 matrix JSON from shadow_replay_round2_alfworld.py (rows =
(version, prefix) records with a ``features`` dict plus aux_calls /
guidance_head / active_components / component_errors extras).

Feature vector per row (bank BEHAVIOR only — prefix position is excluded so
the projection separates harness versions, not episode positions):
  the 6 canonical §8 features (binary)
  + aux_calls            (count of would-call aux model requests)
  + guidance_len         (log1p chars of the injected guidance head)
  + active_components    (how many bank components were live at the decision)
  + component_errors     (hook errors)
= 10 dimensions.

Projection: ONE UMAP fit across ALL versions simultaneously (fixed
random_state=42, n_neighbors=min(15, n-1), min_dist=0.1) — points from every
bank version share the same embedding, so version differences are directly
comparable; version centroids are drawn in evolution order with arrows
(the §8 "version trajectory").  Report JSON carries the method, parameters,
per-version centroids and pairwise centroid L2 distances.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _row_vector(row: dict) -> list[float]:
    f = row["features"]
    guidance = str(row.get("guidance_head") or "")
    return [
        float(f.get("guidance_injection", 0)),
        float(f.get("observation_rewrite", 0)),
        float(f.get("premature_finish_block", 0)),
        float(f.get("aux_verifier_request", 0)),
        float(f.get("repeated_failed_block", 0)),
        float(f.get("trigger", 0)),
        float(row.get("aux_calls", 0) or 0),
        math.log1p(len(guidance)),
        float(len(row.get("active_components") or ())),
        float(len(row.get("component_errors") or {})),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", required=True, help="§8 matrix JSON (shadow replay output)")
    ap.add_argument("--out-png", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--random-state", type=int, default=42)
    args = ap.parse_args()

    data = json.loads(Path(args.matrix).read_text(encoding="utf-8"))
    rows = data["rows"]
    versions = list(data["matrix"].keys())
    if not rows or not versions:
        print("FATAL: empty matrix", flush=True)
        return 2

    X = np.array([_row_vector(r) for r in rows], dtype=float)
    labels = [r["version"] for r in rows]
    print(f"feature matrix: {X.shape}, versions: {versions}")

    # standardize columns (features live on different scales: binary vs counts)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Xs = (X - mu) / sd

    method = "umap"
    try:
        import umap

        n_neighbors = min(15, max(2, Xs.shape[0] - 1))
        emb = umap.UMAP(
            n_components=2,
            random_state=args.random_state,
            n_neighbors=n_neighbors,
            min_dist=0.1,
        ).fit_transform(Xs)
    except Exception as e:  # honest fallback, labeled in the report
        from sklearn.decomposition import PCA

        emb = PCA(n_components=2, random_state=args.random_state).fit_transform(Xs)
        method = f"pca_fallback({type(e).__name__})"
        print(f"UMAP unavailable ({e}) — PCA fallback")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(9, 7))
    centroids = {}
    for i, v in enumerate(versions):
        pts = emb[[j for j, l in enumerate(labels) if l == v]]
        centroids[v] = pts.mean(axis=0)
        ax.scatter(pts[:, 0], pts[:, 1], s=18, alpha=0.55, color=cmap(i), label=v, edgecolors="none")
    # version trajectory: centroid → centroid arrows in evolution order
    for i in range(len(versions) - 1):
        a, b = centroids[versions[i]], centroids[versions[i + 1]]
        ax.annotate(
            "",
            xy=(b[0], b[1]), xytext=(a[0], a[1]),
            arrowprops=dict(arrowstyle="-|>", lw=2.2, color="black", alpha=0.8),
        )
    for i, v in enumerate(versions):
        c = centroids[v]
        ax.annotate(v, (c[0], c[1]), fontsize=11, fontweight="bold",
                    ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=cmap(i), alpha=0.9))
    ax.set_title(f"Round-B2 harness versions — §8 prefix-behavior map ({method})")
    ax.legend(loc="best", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    out_png = Path(args.out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    print(f"png: {out_png}")

    pair_d = {}
    for i, a in enumerate(versions):
        for b in versions[i + 1:]:
            pair_d[f"{a}->{b}"] = round(float(np.linalg.norm(centroids[a] - centroids[b])), 4)
    report = {
        "method": method,
        "random_state": args.random_state,
        "n_rows": len(rows),
        "n_versions": len(versions),
        "feature_names": [
            "guidance_injection", "observation_rewrite", "premature_finish_block",
            "aux_verifier_request", "repeated_failed_block", "trigger",
            "aux_calls", "guidance_len_log1p", "active_components", "component_errors",
        ],
        "versions_in_order": versions,
        "centroids_2d": {v: [round(float(c[0]), 3), round(float(c[1]), 3)] for v, c in centroids.items()},
        "centroid_pairwise_l2": pair_d,
        "matrix": data.get("matrix"),
        "deltas": data.get("deltas"),
        "top_movers": data.get("top_movers"),
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out_json": str(out_json), "method": method,
                      "centroid_pairwise_l2": pair_d}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
