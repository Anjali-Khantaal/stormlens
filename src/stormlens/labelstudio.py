"""Label Studio integration: labelling config, task export and annotation import.

Annotators mark evidence spans directly in the passage (so offsets are exact), set per-span attributes,
and draw relations ("offsets", "explains") between spans. Install: pip install label-studio; then
`label-studio start`, create a project, paste labelstudio/config.xml, import tasks.json.
"""
from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

from .schema import (
    Attribution,
    BookedLine,
    Cause,
    Certainty,
    Claim,
    Direction,
    Distractor,
    DistractorKind,
    PassageAnnotation,
    PassageLabel,
    Period,
    PeriodType,
    Relation,
    RelationKind,
    Scope,
    Unit,
)


def _choices(name: str, enum, when: str = "Claim", required: bool = True, default: str | None = None) -> str:
    opts = "\n".join(f'      <Choice value="{m.value}"/>' for m in enum)
    req = ' required="true"' if required else ""
    return (f'  <View visibleWhen="region-selected" whenLabelValue="{when}">\n'
            f'    <Header value="{name}" size="6"/>\n'
            f'    <Choices name="{name}" toName="text" perRegion="true" choice="single-radio"{req}'
            f' whenTagName="span" whenLabelValue="{when}" layout="inline">\n{opts}\n    </Choices>\n  </View>')


def config_xml() -> str:
    distractors = "\n".join(f'    <Label value="{d.value}" background="#9e9e9e"/>' for d in DistractorKind)
    labels = "\n".join(f'    <Choice value="{m.value}"/>' for m in PassageLabel)
    return f"""<View>
  <Header value="$issuer · $form $doc_type · filed $filed · section: $section"/>
  <Header value="Event: $event" size="5"/>
  <Labels name="span" toName="text">
    <Label value="Claim" background="#1b7f5c"/>
{distractors}
  </Labels>
  <Text name="text" value="$text" granularity="symbol"/>
  <Relations>
    <Relation value="{RelationKind.offsets.value}"/>
    <Relation value="{RelationKind.explains.value}"/>
  </Relations>
  <Header value="Passage label" size="5"/>
  <Choices name="passage_label" toName="text" choice="single-radio" required="true" layout="inline">
{labels}
  </Choices>
{_choices("cause", Cause)}
{_choices("booked_line", BookedLine)}
{_choices("scope", Scope)}
{_choices("direction", Direction)}
{_choices("certainty", Certainty)}
{_choices("attribution", Attribution)}
{_choices("period_type", PeriodType)}
{_choices("unit", Unit, required=False)}
  <View visibleWhen="region-selected" whenLabelValue="Claim">
    <Header value="value (unsigned, normalized; leave empty if none)" size="6"/>
    <TextArea name="value" toName="text" perRegion="true" maxSubmissions="1" whenTagName="span" whenLabelValue="Claim"/>
    <Header value="facility (if named)" size="6"/>
    <TextArea name="facility" toName="text" perRegion="true" maxSubmissions="1" whenTagName="span" whenLabelValue="Claim"/>
    <Header value="metric (short name)" size="6"/>
    <TextArea name="metric" toName="text" perRegion="true" maxSubmissions="1" whenTagName="span" whenLabelValue="Claim"/>
  </View>
  <TextArea name="notes" toName="text" placeholder="Notes (not scored)" maxSubmissions="1"/>
</View>
"""


def export_tasks(sample: pd.DataFrame, event_name: str, path: str | Path, only_recheck: bool = False) -> int:
    """Write Label Studio tasks. The recheck file is shuffled (deterministically) so the second pass does not
    follow the first pass's order."""
    rows = sample[sample["recheck"].astype(bool)] if only_recheck else sample
    if only_recheck:
        import hashlib
        rows = rows.assign(_o=[hashlib.sha256(f"order|{p}".encode()).hexdigest() for p in rows["passage_id"]])
        rows = rows.sort_values("_o").drop(columns="_o")
    tasks = [{"data": {"passage_id": r.passage_id, "text": r.text, "issuer": r.issuer, "form": r.form,
                       "doc_type": r.doc_type, "filed": str(r.filed)[:10], "section": r.section, "url": r.url,
                       "event": event_name}} for r in rows.itertuples()]
    Path(path).write_text(json.dumps(tasks, indent=1, ensure_ascii=False), encoding="utf-8")
    return len(tasks)


def _one(values: list | None) -> str | None:
    if not values:
        return None
    v = values[0]
    return v.strip() if isinstance(v, str) else v


def import_annotations(export_path: str | Path, annotator_map: dict[str, str],
                       default: str | None = None) -> list[PassageAnnotation]:
    """Convert a Label Studio JSON export into validated PassageAnnotation objects.

    annotator_map maps Label Studio user ids/emails (as strings) to 'primary' or 'recheck'; `default` assigns
    every annotation to one label set (simplest: one Label Studio project per pass).
    Tasks without a submitted annotation are skipped; skipped (cancelled) annotations are ignored."""
    tasks = json.loads(Path(export_path).read_text(encoding="utf-8"))
    out: list[PassageAnnotation] = []
    for task in tasks:
        pid = task["data"]["passage_id"]
        for ann in task.get("annotations", []):
            if ann.get("was_cancelled"):
                continue
            who = ann.get("completed_by")
            who = who.get("email") if isinstance(who, dict) else who
            annotator = default or annotator_map.get(str(who), str(who))
            try:
                out.append(_convert(pid, annotator, ann.get("result", [])))
            except Exception as exc:  # point the annotator at the passage to fix
                text = task["data"].get("text", "")[:80]
                raise ValueError(f"Passage {pid} ('{text}...') has a labelling problem: {exc}") from exc
    return out


def _convert(pid: str, annotator: str, results: list[dict]) -> PassageAnnotation:
    regions: dict[str, dict] = {}
    relations, label, notes = [], None, ""
    for r in results:
        if r.get("type") == "relation":
            relations.append(r)
            continue
        name, value = r.get("from_name"), r.get("value", {})
        if name == "passage_label":
            label = _one(value.get("choices"))
            continue
        if name == "notes":
            notes = _one(value.get("text")) or ""
            continue
        reg = regions.setdefault(r["id"], {})
        if name == "span":
            reg["span"] = (int(value["start"]), int(value["end"]))
            reg["tag"] = _one(value.get("labels"))
        elif r.get("type") == "choices":
            reg[name] = _one(value.get("choices"))
        elif r.get("type") == "textarea":
            reg[name] = _one(value.get("text"))
    claims, distractors, ids = [], [], []
    for rid, reg in regions.items():
        if "span" not in reg:
            continue
        start, end = reg["span"]
        if reg.get("tag") == "Claim":
            raw = (reg.get("value") or "").replace(",", "")
            try:
                value = Decimal(raw) if raw else None
            except InvalidOperation as exc:
                raise ValueError(f"{pid}: value '{raw}' is not a number") from exc
            claims.append(Claim(
                cause=reg.get("cause"), booked_line=reg.get("booked_line") or "not_stated", scope=reg.get("scope"),
                direction=reg.get("direction"), certainty=reg.get("certainty") or "actual",
                attribution=reg.get("attribution") or "dated_event", value=value,
                unit=reg.get("unit") if value is not None else None, facility=reg.get("facility") or None,
                metric=reg.get("metric") or None, period=Period(type=reg.get("period_type") or "unknown"),
                evidence_start=start, evidence_end=end))
            ids.append(rid)
        elif reg.get("tag"):
            distractors.append(Distractor(kind=reg["tag"], start=start, end=end))
    rels = []
    for r in relations:
        if r["from_id"] in ids and r["to_id"] in ids:
            for kind in r.get("labels") or []:
                rels.append(Relation(kind=kind, source=ids.index(r["from_id"]), target=ids.index(r["to_id"])))
    if label is None:
        raise ValueError(f"{pid}: passage label missing")
    return PassageAnnotation(passage_id=pid, annotator=annotator, label=label, claims=claims,
                             distractors=distractors, relations=rels, notes=notes)
