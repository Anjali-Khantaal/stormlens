"""Balanced, deterministic, documented sampling.

Targets a mix of proxy strata (about half likely impacts, deliberate hard negatives, some background),
caps any single issuer's share, spreads across document types, and never pads: if a stratum is short,
the shortfall is reported instead of filled with something else silently.
"""
from __future__ import annotations

import hashlib
import math

import pandas as pd

from .config import SamplingSpec
from .text import normalize


def _rank(seed: str, pid: str) -> str:
    return hashlib.sha256(f"{seed}|{pid}".encode()).hexdigest()


def balanced_sample(pool: pd.DataFrame, spec: SamplingSpec) -> tuple[pd.DataFrame, dict]:
    if pool.empty:
        raise ValueError("Empty candidate pool")
    pool = pool.copy()
    # the same paragraph often appears in several exhibits filed the same day; keep one copy per issuer and day
    # (a repeat in a LATER filing is kept: it is a restatement that matters for the Level-2 record)
    pool["_norm"] = pool["text"].map(lambda t: normalize(t).lower())
    pool = pool.sort_values(["cik", "filed", "doc_type", "paragraph_index"]).drop_duplicates(
        ["cik", "filed", "_norm"]).drop(columns="_norm")
    pool["_rank"] = [_rank(spec.seed, p) for p in pool["passage_id"]]
    targets = {s: int(round(spec.size * w)) for s, w in spec.target_mix.items()}
    drift = spec.size - sum(targets.values())
    targets["background"] = targets.get("background", 0) + drift
    issuer_cap = max(1, math.floor(spec.size * spec.max_issuer_share))

    chosen: list[str] = []
    per_issuer: dict[int, int] = {}
    report = {"targets": targets, "achieved": {}, "shortfall": {}, "issuer_cap": issuer_cap}
    # rarest strata first so caps do not starve them
    order = sorted(targets, key=lambda s: (pool["stratum"] == s).sum())
    for stratum in order:
        need = targets[stratum]
        cand = pool[(pool["stratum"] == stratum) & (~pool["passage_id"].isin(chosen))]
        # round-robin over document types, then over issuers, by deterministic rank
        cand = cand.sort_values("_rank")
        buckets = [g for _, g in cand.groupby("doc_type", sort=True)]
        picked = []
        pointers = [0] * len(buckets)
        while len(picked) < need and any(p < len(b) for p, b in zip(pointers, buckets)):
            for i, b in enumerate(buckets):
                while pointers[i] < len(b):
                    row = b.iloc[pointers[i]]
                    pointers[i] += 1
                    if per_issuer.get(row["cik"], 0) >= issuer_cap:
                        continue
                    picked.append(row["passage_id"])
                    per_issuer[row["cik"]] = per_issuer.get(row["cik"], 0) + 1
                    break
                if len(picked) >= need:
                    break
        chosen.extend(picked)
        report["achieved"][stratum] = len(picked)
        if len(picked) < need:
            report["shortfall"][stratum] = need - len(picked)
    anchors = []
    for frag in spec.anchors:
        hit = pool[pool["text"].str.contains(frag, regex=False) & ~pool["passage_id"].isin(chosen)]
        if hit.empty:
            report.setdefault("anchors_not_found", []).append(frag)
            continue
        anchors.append(hit.sort_values(["filed", "_rank"]).iloc[0]["passage_id"])
    sample = pool[pool["passage_id"].isin(chosen + anchors)].drop(columns="_rank").sort_values(
        ["cik", "filed", "paragraph_index"]).reset_index(drop=True)
    sample["anchor"] = sample["passage_id"].isin(anchors)
    report["anchors"] = len(anchors)
    sample["recheck"] = _recheck_flags(sample, spec)
    report.update({"size": len(sample), "pool_size": len(pool),
                   "pool_strata": pool["stratum"].value_counts().to_dict(),
                   "issuers": sample.groupby("issuer").size().to_dict(),
                   "doc_types": sample["doc_type"].value_counts().to_dict(),
                   "recheck": int(sample["recheck"].sum())})
    return sample, report


def _recheck_flags(sample: pd.DataFrame, spec: SamplingSpec) -> list[bool]:
    """Stratified subset labelled a second time (by the same person later, or by a second annotator)."""
    flags = pd.Series(False, index=sample.index)
    for _, g in sample.groupby("stratum"):
        k = max(1, round(len(g) * spec.recheck_share)) if len(g) else 0
        ranked = sorted(g.index, key=lambda i: _rank("recheck|" + spec.seed, sample.at[i, "passage_id"]))
        flags.loc[ranked[:k]] = True
    return flags.tolist()
