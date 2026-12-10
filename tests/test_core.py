"""Unit tests on invented text only."""
from decimal import Decimal

import pytest
from pydantic import ValidationError

from stormlens import codebook
from stormlens.schema import Claim, ModelOutput, PassageAnnotation, strict_json_schema
from stormlens.text import locate, mask_numbers, parse_quantities, supports

TEXT = ("The February freeze idled our Alder plant for four days. We recognized a $95 million gain on the "
        "net settlement of gas contracts, which partly offset repair costs of $750,000 and 90 thousand tons of "
        "lost output. Henry Hub reached $23.50 per MMBtu.")


def test_locate_tolerates_whitespace_and_curly_quotes():
    text = "The company’s  Alder plant\nwas idle."
    s, e = locate("company's Alder plant was idle", text)
    assert text[s:e] == "company’s  Alder plant\nwas idle"
    assert locate("not there", text) is None


@pytest.mark.parametrize("value,unit", [(95, "USDm"), (0.75, "USDm"), (90000, "tons"), (23.5, "USD_per_MMBtu"),
                                        (4, "days")])
def test_quantities_are_normalized(value, unit):
    assert supports(Decimal(str(value)), unit, TEXT)


def test_unsupported_numbers_are_caught():
    assert not supports(Decimal("112"), "USDm", TEXT)
    assert not supports(Decimal("95"), "tons", TEXT)
    units = {q.unit for q in parse_quantities("$1.2 billion and 3% and 2.5 million metric tons")}
    assert units == {"USDm", "percent", "metric_tonnes"}


def test_mask_numbers():
    assert mask_numbers("a $1,234.5 million gain in 2021") == "a $[N] million gain in [N]"


def test_claim_rules():
    base = dict(cause="gas_contract", scope="component", direction="gain", evidence_start=0, evidence_end=5)
    Claim(**base, value=Decimal("95"), unit="USDm")
    with pytest.raises(ValidationError):
        Claim(**base, value=Decimal("95"))                        # unit missing
    with pytest.raises(ValidationError):
        Claim(**{**base, "scope": "company_net"})                 # net scope needs net_result cause
    with pytest.raises(ValidationError):
        Claim(**base, value=Decimal("-1"), unit="USDm")           # unsigned


def test_passage_rules_and_offset_direction():
    gain = dict(cause="gas_contract", scope="component", direction="gain", evidence_start=0, evidence_end=5)
    loss = dict(cause="cost", scope="component", direction="loss", evidence_start=6, evidence_end=9)
    ok = PassageAnnotation(passage_id="x", annotator="a", label="impact", claims=[gain, loss],
                           relations=[{"kind": "offsets", "source": 1, "target": 0}])
    assert ok.offset_mentioned
    with pytest.raises(ValidationError):
        PassageAnnotation(passage_id="x", annotator="a", label="impact", claims=[gain, loss],
                          relations=[{"kind": "offsets", "source": 0, "target": 1}])  # wrong way round
    with pytest.raises(ValidationError):
        PassageAnnotation(passage_id="x", annotator="a", label="context", claims=[gain])
    with pytest.raises(ValidationError):
        PassageAnnotation(passage_id="x", annotator="a", label="forecast", claims=[gain])


def test_strict_schema_closes_every_object():
    schema = strict_json_schema(ModelOutput)

    def walk(node):
        if isinstance(node, dict):
            if "properties" in node:
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(schema)


def test_codebook_example_is_valid_and_rules_are_shared():
    ModelOutput.model_validate(codebook.EXAMPLE_OUTPUT)
    for quote in (c["evidence_quote"] for c in codebook.EXAMPLE_OUTPUT["claims"]):
        assert locate(quote, codebook.EXAMPLE_PASSAGE)
    md, prompt = codebook.render_markdown(), codebook.system_prompt()
    assert "economic source" in md and "economic source" in prompt
    assert "Spans that are not claims" in md and "Spans that are not claims" not in prompt
