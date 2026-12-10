"""Agreement between two label sets for the same passages: the first pass and a later second pass by the
same person (test-retest consistency), or two different annotators. Passage labels (kappa, per class),
claim-level F1 and offset agreement."""
from __future__ import annotations

from collections import Counter

from .evaluate import match
from .schema import PassageAnnotation, PassageLabel


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def agreement(primary: dict[str, PassageAnnotation], second: dict[str, PassageAnnotation]) -> dict:
    ids = sorted(set(primary) & set(second))
    a = [primary[i].label.value for i in ids]
    b = [second[i].label.value for i in ids]
    per_class = {}
    for lab in PassageLabel:
        x, y = a.count(lab.value), b.count(lab.value)
        both = sum(p == q == lab.value for p, q in zip(a, b))
        per_class[lab.value] = {"first": x, "second": y, "both": both,
                                "specific_agreement": (2 * both / (x + y)) if x + y else None}
    same_claims = total_a = total_b = 0
    for i in ids:
        ga, gb = primary[i].claims, second[i].claims
        total_a += len(ga)
        total_b += len(gb)
        for ia, ib in match(ga, gb):
            ca, cb = ga[ia], gb[ib]
            same_claims += (ca.cause, ca.scope, ca.direction, ca.value, ca.unit) == \
                           (cb.cause, cb.scope, cb.direction, cb.value, cb.unit)
    f1 = 2 * same_claims / (total_a + total_b) if total_a + total_b else None
    offsets = sum(primary[i].offset_mentioned == second[i].offset_mentioned for i in ids)
    return {"n": len(ids), "label_agreement": sum(x == y for x, y in zip(a, b)) / len(ids) if ids else None,
            "label_kappa": cohen_kappa(a, b), "per_class": per_class, "claim_f1": f1,
            "offset_agreement": offsets / len(ids) if ids else None}
