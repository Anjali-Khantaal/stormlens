"""Turn model outputs into grounded predictions, and the four extraction methods compared in the study.

Methods (an ablation ladder):
  keyword         lexical rules only (a floor)
  zero_shot       one structured-output LLM call
  zero_shot_rules zero_shot + deterministic checks (drop ungrounded numbers, demote unsupported net claims)
  verified        zero_shot_rules + an LLM critic pass that re-checks each claim against the passage
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from decimal import Decimal

from pydantic import ValidationError

from . import codebook
from .llm import LLMClient
from .schema import (
    Attribution,
    BookedLine,
    Cause,
    Certainty,
    Claim,
    Direction,
    ModelClaim,
    ModelOutput,
    PassageLabel,
    Period,
    PeriodType,
    Relation,
    Scope,
    VerifierOutput,
    strict_json_schema,
)
from .text import locate, mask_numbers, parse_quantities, supports

NET_CUES = re.compile(r"\b(net|overall|in total|total (impact|effect)|combined|aggregate|net-net|all-in)\b", re.I)
FORWARD_CUES = re.compile(r"\b(expect\w*|anticipat\w*|will|outlook|guidance|project\w*|forecast\w*)\b", re.I)
PRICE_CUES = re.compile(r"\b(henry hub|per mmbtu|/mmbtu|spot price|benchmark|index price|market price)\b", re.I)


@dataclass
class Prediction:
    passage_id: str
    method: str
    label: PassageLabel | None
    claims: list[Claim] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    ungrounded: list[dict] = field(default_factory=list)   # claims whose evidence quote is not in the passage
    invalid: list[dict] = field(default_factory=list)      # claims violating schema rules
    flags: list[dict] = field(default_factory=list)        # deterministic check results
    error: str | None = None
    raw: str = ""
    latency_s: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None

    def to_record(self) -> dict:
        return {"passage_id": self.passage_id, "method": self.method,
                "label": self.label.value if self.label else None,
                "claims": json.dumps([c.model_dump(mode="json") for c in self.claims]),
                "relations": json.dumps([r.model_dump(mode="json") for r in self.relations]),
                "ungrounded": json.dumps(self.ungrounded), "invalid": json.dumps(self.invalid),
                "flags": json.dumps(self.flags), "error": self.error, "raw": self.raw,
                "latency_s": self.latency_s, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens}

    @classmethod
    def from_record(cls, r: dict) -> Prediction:
        return cls(passage_id=r["passage_id"], method=r["method"],
                   label=PassageLabel(r["label"]) if r.get("label") else None,
                   claims=[Claim.model_validate(c) for c in json.loads(r["claims"])],
                   relations=[Relation.model_validate(x) for x in json.loads(r["relations"])],
                   ungrounded=json.loads(r["ungrounded"]), invalid=json.loads(r["invalid"]),
                   flags=json.loads(r["flags"]), error=r.get("error"), raw=r.get("raw") or "")


def ground(passage_id: str, method: str, text: str, out: ModelOutput) -> Prediction:
    pred = Prediction(passage_id, method, out.label)
    index_map: dict[int, int] = {}
    for i, mc in enumerate(out.claims):
        span = locate(mc.evidence_quote, text)
        if span is None:
            pred.ungrounded.append(mc.model_dump(mode="json"))
            continue
        try:
            claim = Claim(cause=mc.cause, booked_line=mc.booked_line, scope=mc.scope, direction=mc.direction,
                          certainty=mc.certainty, attribution=mc.attribution,
                          value=None if mc.value is None else Decimal(str(mc.value)),
                          unit=mc.unit if mc.value is not None else None, facility=mc.facility,
                          metric=mc.metric, period=Period(type=mc.period_type),
                          evidence_start=span[0], evidence_end=span[1])
        except ValidationError as exc:
            pred.invalid.append({"claim": mc.model_dump(mode="json"), "error": str(exc.errors()[0]["msg"])})
            continue
        index_map[i] = len(pred.claims)
        pred.claims.append(claim)
    for r in out.relations:
        if r.source in index_map and r.target in index_map and r.source != r.target:
            pred.relations.append(Relation(kind=r.kind, source=index_map[r.source], target=index_map[r.target]))
    return pred


def user_message(issuer: str, event_name: str, text: str) -> str:
    return json.dumps({"issuer": issuer, "event": event_name, "passage": text}, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------

def keyword_method(passage_id: str, issuer: str, event_name: str, text: str, event_names: list[str]) -> Prediction:
    ev = re.compile("|".join(map(re.escape, event_names)) + r"|\b(storm|freeze|winter|cold|hurricane|weather)\b", re.I)
    impact = re.compile(r"\b(curtail|outage|shut|idle|lost|reduced|lower|force majeure|repair|damage|"
                        r"insurance|settle|gain|loss|disrupt|restrict)\w*", re.I)
    if not ev.search(text) or not impact.search(text):
        return Prediction(passage_id, "keyword", PassageLabel.context)
    pred = Prediction(passage_id, "keyword", PassageLabel.impact)
    for q in parse_quantities(text):
        if q.unit == "USD_per_MMBtu":
            continue
        s = max(text.rfind(".", 0, q.start) + 1, 0)
        e = text.find(".", q.end)
        e = len(text) if e < 0 else e + 1
        sentence = text[s:e].lower()
        if q.unit == "USDm":
            cause = (Cause.gas_contract if "gas" in sentence and re.search("settle|contract", sentence) else
                     Cause.insurance if "insurance" in sentence else
                     Cause.sales if re.search("sales|revenue", sentence) else
                     Cause.cost if re.search("cost|expense|repair", sentence) else Cause.other)
            direction = Direction.gain if re.search(r"\bgain|recover|benefit", sentence) else Direction.loss
        else:
            cause, direction = Cause.operations, Direction.loss
        pred.claims.append(Claim(cause=cause, scope=Scope.component, direction=direction,
                                 certainty=Certainty.actual, attribution=Attribution.implied,
                                 booked_line=BookedLine.not_stated, value=q.value, unit=q.unit,
                                 evidence_start=s + (len(text[s:e]) - len(text[s:e].lstrip())), evidence_end=e))
    if not pred.claims:
        pred.claims.append(Claim(cause=Cause.operations, scope=Scope.component, direction=Direction.loss,
                                 attribution=Attribution.implied, evidence_start=0, evidence_end=len(text)))
    return pred


def zero_shot(client: LLMClient, passage_id: str, issuer: str, event_name: str, text: str,
              masked: bool = False) -> Prediction:
    shown = mask_numbers(text) if masked else text
    res = client.structured(codebook.system_prompt(), user_message(issuer, event_name, shown), ModelOutput,
                            strict_json_schema(ModelOutput))
    name = "zero_shot_masked" if masked else "zero_shot"
    if res.parsed is None:
        p = Prediction(passage_id, name, None, error=res.error, raw=res.raw)
    else:
        p = ground(passage_id, name, shown, res.parsed)
        p.raw = res.raw
    p.latency_s, p.input_tokens, p.output_tokens = res.latency_s, res.input_tokens, res.output_tokens
    return p


def rule_checks(pred: Prediction, text: str) -> Prediction:
    """Deterministic verification. Drops numbers the evidence does not contain; demotes company_net claims
    whose evidence has no net/overall language; flags forward-looking or market-price evidence."""
    kept, flags = [], []
    for i, c in enumerate(pred.claims):
        ev = text[c.evidence_start:c.evidence_end]
        if c.value is not None and not supports(c.value, c.unit.value, ev):
            flags.append({"claim": i, "check": "number_not_in_evidence", "action": "drop"})
            continue
        if c.scope == Scope.company_net and not NET_CUES.search(ev):
            flags.append({"claim": i, "check": "net_without_net_language", "action": "demote_to_component"})
            c = c.model_copy(update={"scope": Scope.component, "cause": Cause.other})
        if c.certainty != Certainty.expected and FORWARD_CUES.search(ev) and not re.search(
                r"\b(was|were|had|recognized|recorded|incurred|reported)\b", ev, re.I):
            flags.append({"claim": i, "check": "forward_looking_language", "action": "flag"})
        if PRICE_CUES.search(ev) and c.cause not in (Cause.gas_contract, Cause.cost):
            flags.append({"claim": i, "check": "market_price_language", "action": "flag"})
        kept.append((i, c))
    new_index = {old: new for new, (old, _) in enumerate(kept)}
    rels = [r.model_copy(update={"source": new_index[r.source], "target": new_index[r.target]})
            for r in pred.relations if r.source in new_index and r.target in new_index]
    out = Prediction(**{**pred.__dict__, "claims": [c for _, c in kept], "relations": rels,
                        "flags": pred.flags + flags})
    if out.label == PassageLabel.impact and not out.claims:
        out.label = PassageLabel.context
    return out


VERIFIER_PROMPT = (
    "You are checking another model's extraction against the passage, using the same rules. For each claim "
    "decide keep, revise or drop. Drop claims that report a market or benchmark price as the company's own "
    "cost, a forecast as a realized effect, a figure for another period or event, or a number not in the "
    "passage. Revise claims whose scope (component vs company_net), direction, cause, value or unit is wrong. "
    "Never invent new claims. Deterministic check results are provided as hints.\n\nRULES:\n"
)


def verified(client: LLMClient, base: Prediction, issuer: str, event_name: str, text: str) -> Prediction:
    checked = rule_checks(base, text)
    if checked.label is None:
        return Prediction(**{**checked.__dict__, "method": "verified"})
    claims_view = [{"index": i, **c.model_dump(mode="json", exclude={"evidence_start", "evidence_end"}),
                    "evidence_quote": text[c.evidence_start:c.evidence_end]} for i, c in enumerate(checked.claims)]
    payload = json.dumps({"issuer": issuer, "event": event_name, "passage": text, "label": checked.label.value,
                          "claims": claims_view, "relations": [r.model_dump(mode="json") for r in checked.relations],
                          "checks": checked.flags}, ensure_ascii=False, default=str)
    res = client.structured(VERIFIER_PROMPT + codebook.system_prompt(), payload, VerifierOutput,
                            strict_json_schema(VerifierOutput))
    if res.parsed is None:
        return Prediction(**{**checked.__dict__, "method": "verified", "error": f"verifier: {res.error}"})
    final: list[ModelClaim] = []
    for v in sorted(res.parsed.verdicts, key=lambda v: v.index):
        if not (0 <= v.index < len(checked.claims)) or v.verdict == "drop":
            continue
        if v.verdict == "revise" and v.revised is not None:
            final.append(v.revised)
        else:
            c = checked.claims[v.index]
            final.append(ModelClaim(cause=c.cause, booked_line=c.booked_line, scope=c.scope, direction=c.direction,
                                    certainty=c.certainty, attribution=c.attribution,
                                    value=None if c.value is None else float(c.value), unit=c.unit,
                                    facility=c.facility, metric=c.metric,
                                    period_type=c.period.type if c.period else PeriodType.unknown,
                                    evidence_quote=text[c.evidence_start:c.evidence_end]))
    out = ground(base.passage_id, "verified", text,
                 ModelOutput(label=res.parsed.label, claims=final, relations=res.parsed.relations))
    out.flags = checked.flags
    out.raw = base.raw + "\n---verifier---\n" + res.raw
    out.latency_s = (base.latency_s or 0) + res.latency_s
    return out
