#!/usr/bin/env python3
"""TS19 plan expansion (source -> target -> seed units, group names, hyperparameters)."""
from __future__ import annotations

import re
from pathlib import Path

SOURCES = ("machine-1-1", "machine-2-1", "machine-3-3")
ROUTES = {
    "machine-1-1": ["machine-1-2", "machine-1-3", "machine-1-4", "machine-1-5",
                     "machine-1-6", "machine-1-7", "machine-1-8", "machine-2-2",
                     "machine-2-5", "machine-2-8", "machine-3-2", "machine-3-5",
                     "machine-3-8"],
    "machine-2-1": ["machine-2-2", "machine-2-3", "machine-2-4", "machine-2-5",
                     "machine-2-6", "machine-2-7", "machine-2-8", "machine-2-9"],
    "machine-3-3": ["machine-3-1", "machine-3-2", "machine-3-4", "machine-3-5",
                     "machine-3-6", "machine-3-7", "machine-3-8", "machine-3-9",
                     "machine-3-10", "machine-3-11"],
}
CORE_SOURCES = ("machine-1-1", "machine-2-1")
CORE_TARGETS = ("machine-2-2", "machine-2-5", "machine-2-8")
SEEDS = (42, 1234, 2026)

MAIN_GROUPS = [
    "Frozen", "NH_UU", "M1P0T0",
    "M1P0TU", "M1P0TG",
    "M1PST0", "M1PSTU", "M1PSTG",
    "M1PAT0", "M1PATU", "M1PATG",
]
CORE_EXTRA_GROUPS = (
    ["M0P0TU", "M0P0TG",
     "M0PST0", "M0PSTU", "M0PSTG",
     "M0PAT0", "M0PATU", "M0PATG"]
    + ["M1P%sT%s_%s" % (p, t, s)
       for p in ("S", "A") for t in ("0", "G")
       for s in ("top", "stable", "match1", "match2", "match3")]
    + ["M1P0TR1", "M1P0TR2", "M1P0TR3"]
)
ALL_GROUPS = MAIN_GROUPS + CORE_EXTRA_GROUPS
OLD_GROUPS = ("Frozen", "NH_UU", "M1P0T0")
GROUP_RE = re.compile(r"^M([01])P(0|S|A)T(0|U|G|R[123])(?:_(top|stable|match[123]))?$")


def parse_group(name):
    if name in ("Frozen", "NH_UU"):
        return {"name": name, "kind": name, "M": 0, "P": "0", "T": "0", "pool": None, "suffix": None}
    m = GROUP_RE.match(name)
    if not m:
        raise ValueError("bad TS19 group name: " + str(name))
    M, P, T, suffix = m.groups()
    if suffix is not None and (P == "0" or M != "1" or T not in ("0", "G")):
        raise ValueError("bad suffix placement: " + name)
    if name == "M1P0T0":
        return {"name": name, "kind": "M1P0T0", "M": 1, "P": "0", "T": "0", "pool": None, "suffix": None,
                "reuse_old": "NH_G60"}
    return {"name": name, "kind": "train", "M": int(M), "P": P, "T": T,
            "pool": suffix if suffix is not None else ("H" if P != "0" else None),
            "suffix": suffix}


def is_core(source, target):
    return source in CORE_SOURCES and target in CORE_TARGETS


def groups_for(source, target):
    return MAIN_GROUPS + CORE_EXTRA_GROUPS if is_core(source, target) else MAIN_GROUPS


def units_for(routes=None, seeds=None):
    routes = ROUTES if routes is None else routes
    seeds = SEEDS if seeds is None else seeds
    out = []
    for source, targets in routes.items():
        for target in targets:
            for seed in seeds:
                out.append("%s/%s/seed%d" % (source, target, int(seed)))
    return out


def real_model():
    return {"num_inputs": 38, "num_classes": 2, "channels": [128, 256, 512],
            "kernel_size": 7, "dilation_factor": 3, "stride": 1, "dropout": 0.1}


def real_plan():
    routes = {s: list(ROUTES[s]) for s in SOURCES}
    route_meta = {}
    for source, targets in routes.items():
        route_meta[source] = {}
        for target in targets:
            route_meta[source][target] = {
                "core": is_core(source, target),
                "groups": groups_for(source, target),
                "units": ["%s/%s/seed%d" % (source, target, int(s)) for s in SEEDS],
            }
    return {
        "schema": "ts19-blind-plan-v1",
        "experiment": "TS19",
        "parent_plan": "../plan.json",
        "seeds": list(SEEDS),
        "sources": list(SOURCES),
        "routes": routes,
        "route_meta": route_meta,
        "units": units_for(routes, SEEDS),
        "core_sources": list(CORE_SOURCES),
        "core_targets": list(CORE_TARGETS),
        "main_groups": MAIN_GROUPS,
        "core_extra_groups": CORE_EXTRA_GROUPS,
        "all_groups": ALL_GROUPS,
        "old_groups": list(OLD_GROUPS),
        "model": real_model(),
        "window": 100,
        "channels": 38,
        "train": {
            "steps": 200, "batch": 128, "lr": 1e-5, "betas": [0.9, 0.999], "eps": 1e-8,
            "weight_decay": 0.0, "weights": {"M": 1.0, "P": 1.0, "T": 1.0},
            "mmd_sigmas": [0.25, 0.5, 1.0, 2.0],
            "t_margin": 2.0, "eval_batch": 512, "grad_dtype": "float64",
            "losses": {
                "M": "fixed NH_P10 reference, MMD2(reference_batch, encoder(target_g60_batch))",
                "P_S": "mean(relu(p_frozen - p_target)^2) on own P pool batch",
                "P_A": "cross_entropy(logits, class=1 anomaly) on own P pool batch",
                "T": "DACAD target triplet: relu(||a-p||^2 - ||a-n||^2 + 2), all-pairs batch negatives, normalized encoder features",
            },
        },
        "nh": {"steps": 500, "batch": 128, "segments": 10, "removed": 3,
               "lr": 0.001, "wd": 0.0, "fraction": 0.1,
               "kind": "conv", "sharing": "channel", "init": "prefill", "order": "write",
               "basis": "pool", "anchor": "H", "temp": 0.1, "scale": 1.0,
               "init_seed_material": "ts5-v2-recovery-init-v1"},
        "selector": {"top_frac_num": 2, "top_frac_den": 5, "h_frac_num": 1, "h_frac_den": 10,
                     "rank_bins": 50, "match_repeats": 3},
        "stability": {"noise_std": 0.02, "repeats": 4, "noise_tag": 0x4E4F4953,
                      "batch": 256, "score": "-mean(1-cos(z_noise,z_frozen))"},
        "random60_repeats": 3,
        "trip": {"path": "../trip/trip19.py", "interface": "build(x,anchors,seed) -> pos,neg,stats",
                 "x": "float32 raw full target sequence [N+100,38]", "anchors": "[steps,batch] int64 starts",
                 "neg": "[steps,batch,100,38] float32 standardized"},
        "precheck": {"enabled": True, "unit": "machine-1-1/machine-2-2/seed42",
                     "tolerance_mae": 0.0005},
        "reuse": {"old": "TS17/result for source 1-1/2-1, TS18/A/result for source 3-3",
                  "old_groups": {"Frozen": "Frozen", "NH_UU": "NH_UU", "M1P0T0": "NH_G60"}},
        "pack": {"segment_bytes": 134217728},
    }
