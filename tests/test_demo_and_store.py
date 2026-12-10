"""End-to-end: fictional demo, gold lock and the dashboard build."""
import json

import pandas as pd
import pytest

from stormlens.demo import build_demo
from stormlens.schema import PassageAnnotation
from stormlens.store import Store


def test_demo_end_to_end(tmp_path):
    out = build_demo(str(tmp_path / "demo"), "configs/events/demo_fictional.yaml")
    rates = out["critical_rates"]
    assert rates["simulated_verified"] < rates["simulated_zero_shot"]
    s = Store(tmp_path / "demo")
    errs = s.read("errors")
    zs = set(errs[errs["method"] == "simulated_zero_shot"]["error"])
    assert {"component_as_net", "market_price_as_company", "forecast_as_realized", "sign_error",
            "other_period_as_event", "unsupported_number"} <= zs
    screen = s.read("screen_evaluation").set_index(["screen", "budget"])
    assert screen.loc[("hazard_plus_gas", 5), "facility_recall"] == 1.0
    assert screen.loc[("snowfall_state", 5), "facility_recall"] < 1.0

    from stormlens.dashboard import create_app
    app = create_app(str(s.path), "demo")
    assert "timeline-body.children" in app.callback_map


def test_gold_lock(tmp_path):
    s = Store(tmp_path)
    sample = pd.DataFrame([{"passage_id": "a", "text": "x"}, {"passage_id": "b", "text": "y"}])
    anns = [PassageAnnotation(passage_id=p, annotator="primary", label="context") for p in ("a", "b")]
    with pytest.raises(ValueError):
        s.freeze_gold(anns[:1], sample, "primary")          # must cover the sample
    s.freeze_gold(anns, sample, "primary")
    with pytest.raises(ValueError):
        s.freeze_gold(anns, sample, "primary")              # frozen once
    assert set(s.load_gold()) == {"a", "b"}
    lock = json.loads((tmp_path / "gold_lock_primary.json").read_text())
    lock["labels"][0]["label"] = "impact"
    (tmp_path / "gold_lock_primary.json").write_text(json.dumps(lock))
    with pytest.raises(ValueError):
        s.load_gold()                                        # tampering detected
