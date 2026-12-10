"""Single source of truth for the annotation and model-output schema.

Human gold labels, model outputs, the JSON schema sent to models and the
generated codebook all come from the models in this file.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "3.0"


class PassageLabel(str, Enum):
    impact = "impact"                       # a realized company effect attributed to the event
    no_material_effect = "no_material_effect"  # explicit statement of actual continuity / immaterial effect
    forecast = "forecast"                   # event-specific expectation only
    context = "context"                     # benchmark, generic risk, other period, insufficient attribution


class Cause(str, Enum):
    """Economic cause of an effect (NOT the accounting line it was booked to)."""
    operations = "operations"      # physical activity: downtime, curtailment, lost output
    gas_contract = "gas_contract"  # settling, selling or revaluing a gas/energy contract
    cost = "cost"                  # an actual expense: feedstock consumed, repairs, idle overhead, purchased product
    sales = "sales"                # sales volume or revenue
    insurance = "insurance"        # insurance recoveries or claims
    net_result = "net_result"      # an explicit combined company-wide outcome
    other = "other"


class BookedLine(str, Enum):
    """Where the issuer says the effect was recorded. Separate from the economic cause."""
    revenue = "revenue"
    cost_of_sales = "cost_of_sales"
    operating_expense = "operating_expense"
    other_income_expense = "other_income_expense"
    not_stated = "not_stated"
    not_financial = "not_financial"  # physical effects (tons, days)


class Scope(str, Enum):
    component = "component"
    company_net = "company_net"


class Direction(str, Enum):
    gain = "gain"
    loss = "loss"
    mixed = "mixed"
    unknown = "unknown"


class Certainty(str, Enum):
    actual = "actual"
    estimated = "estimated"   # realized but approximate ("about", "approximately", management estimate)
    expected = "expected"     # forward-looking


class Attribution(str, Enum):
    named_event = "named_event"   # names the storm ("Winter Storm Uri")
    dated_event = "dated_event"   # identifies it by date/description ("the February 2021 freeze")
    implied = "implied"           # only implied by context ("weather events during the quarter")


class Unit(str, Enum):
    USDm = "USDm"
    USD_per_MMBtu = "USD_per_MMBtu"
    MMBtu = "MMBtu"
    tons = "tons"
    metric_tonnes = "metric_tonnes"
    percent = "percent"
    percentage_points = "percentage_points"
    days = "days"


class PeriodType(str, Enum):
    event = "event"        # the event window itself
    quarter = "quarter"
    year_to_date = "year_to_date"
    annual = "annual"
    unknown = "unknown"


class DistractorKind(str, Enum):
    """Spans that look like impacts but are not company effects. Used to score critical errors."""
    market_price = "market_price"          # hub/benchmark quote, not the company's own cost
    forecast = "forecast"                  # expectation presented in a realized-impact passage
    other_period = "other_period"          # a different event or reporting period
    generic_risk = "generic_risk"          # boilerplate risk language
    unrelated_offset = "unrelated_offset"  # "partially offset by" language not tied to the event


class RelationKind(str, Enum):
    offsets = "offsets"    # from adverse effect -> to mitigating effect, both attributed to the event
    explains = "explains"  # from component -> to company_net outcome it helps explain


class Period(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: PeriodType = PeriodType.unknown
    start: date | None = None
    end: date | None = None


class Claim(BaseModel):
    """One effect of the event on the issuer, grounded in a character span of the passage."""
    model_config = ConfigDict(extra="forbid")

    cause: Cause
    booked_line: BookedLine = BookedLine.not_stated
    scope: Scope
    direction: Direction
    certainty: Certainty = Certainty.actual
    attribution: Attribution = Attribution.dated_event
    value: Decimal | None = None
    unit: Unit | None = None
    facility: str | None = None
    metric: str | None = Field(None, description="Short name of what is measured, e.g. 'gross ammonia production'")
    period: Period = Field(default_factory=Period)
    evidence_start: int = Field(ge=0)
    evidence_end: int = Field(gt=0)

    @model_validator(mode="after")
    def _check(self) -> Claim:
        if (self.value is None) != (self.unit is None):
            raise ValueError("value and unit must both be present or both absent")
        if self.value is not None and self.value < 0:
            raise ValueError("value is an unsigned magnitude; direction carries the sign")
        if (self.cause == Cause.net_result) != (self.scope == Scope.company_net):
            raise ValueError("cause net_result and scope company_net must be used together")
        if self.evidence_end <= self.evidence_start:
            raise ValueError("evidence span is empty")
        return self

    def key(self) -> tuple:
        """Identity used when matching and de-duplicating."""
        return (self.cause.value, self.scope.value, self.direction.value,
                None if self.value is None else self.value.normalize(),
                None if self.unit is None else self.unit.value,
                (self.facility or "").strip().lower() or None)


class Distractor(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: DistractorKind
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class Relation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: RelationKind
    source: int = Field(ge=0, description="Index into claims")
    target: int = Field(ge=0, description="Index into claims")


class PassageAnnotation(BaseModel):
    """A complete human (gold) or resolved model annotation of one passage."""
    model_config = ConfigDict(extra="forbid")

    passage_id: str
    annotator: str
    label: PassageLabel
    claims: list[Claim] = Field(default_factory=list)
    distractors: list[Distractor] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def _check(self) -> PassageAnnotation:
        if self.label in (PassageLabel.context, PassageLabel.no_material_effect) and self.claims:
            raise ValueError(f"{self.passage_id}: {self.label.value} passages carry no claims")
        if self.label == PassageLabel.impact and not any(
                c.certainty != Certainty.expected for c in self.claims):
            raise ValueError(f"{self.passage_id}: impact passages need at least one realized claim")
        if self.label == PassageLabel.forecast and any(c.certainty != Certainty.expected for c in self.claims):
            raise ValueError(f"{self.passage_id}: forecast passages carry expected claims only")
        for r in self.relations:
            if max(r.source, r.target) >= len(self.claims) or r.source == r.target:
                raise ValueError(f"{self.passage_id}: relation points to a missing claim")
            a, b = self.claims[r.source], self.claims[r.target]
            if r.kind == RelationKind.offsets and not (a.direction == Direction.loss and b.direction in (
                    Direction.gain, Direction.mixed)):
                raise ValueError(f"{self.passage_id}: offsets runs from a loss to a gain or mixed effect")
            if r.kind == RelationKind.explains and b.scope != Scope.company_net:
                raise ValueError(f"{self.passage_id}: explains must point to a company_net claim")
        return self

    @property
    def offset_mentioned(self) -> bool:
        return any(r.kind == RelationKind.offsets for r in self.relations)


# ---------------------------------------------------------------------------
# Model-facing output schema: quotes instead of offsets, plain JSON types only.
# ---------------------------------------------------------------------------

class ModelClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cause: Cause
    booked_line: BookedLine
    scope: Scope
    direction: Direction
    certainty: Certainty
    attribution: Attribution
    value: float | None
    unit: Unit | None
    facility: str | None
    metric: str | None
    period_type: PeriodType
    evidence_quote: str = Field(description="Exact contiguous excerpt from the passage supporting this claim")


class ModelRelation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: RelationKind
    source: int
    target: int


class ModelOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: PassageLabel
    claims: list[ModelClaim]
    relations: list[ModelRelation]


class ClaimVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: int
    verdict: str = Field(description="keep, revise or drop")
    reason: str
    revised: ModelClaim | None


class VerifierOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: PassageLabel
    verdicts: list[ClaimVerdict]
    relations: list[ModelRelation]


def strict_json_schema(model: type[BaseModel]) -> dict:
    """JSON schema accepted by strict structured-output APIs: every object closed, every key required."""
    schema = model.model_json_schema()

    def visit(node):
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node.get("properties", {}).keys())
            for key in ("title", "default", "format"):
                node.pop(key, None)
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(schema)
    return schema


def schema_hash() -> str:
    payload = json.dumps({"version": SCHEMA_VERSION,
                          "gold": PassageAnnotation.model_json_schema(),
                          "model": ModelOutput.model_json_schema()}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()
