"""CLI wiring on the fictional demo (keyword method only, so no API key or network)."""
import json
import shutil
from pathlib import Path

from stormlens.cli import main
from stormlens.demo import build_demo
from stormlens.store import Store

CFG = "configs/events/demo_fictional.yaml"


def test_cli_label_freeze_run_evaluate_dossier(tmp_path, monkeypatch, capsys):
    work = tmp_path / "work"
    build_demo(str(work / "demo_fictional"), CFG)
    s = Store(work / "demo_fictional")
    passages = s.read("passages")
    s.write("sample", passages)                         # treat the demo passages as the frozen sample
    monkeypatch.chdir(tmp_path)
    shutil.copytree(Path(__file__).parents[1] / "configs", tmp_path / "configs")

    main(["--work", str(work), "agreement", "--event", CFG])
    rep = json.loads(capsys.readouterr().out)
    assert rep["n"] == 7 and rep["label_agreement"] == 1.0 and rep["claim_f1"] == 1.0

    main(["--work", str(work), "freeze", "--event", CFG, "--who", "primary"])
    main(["--work", str(work), "run", "--event", CFG, "--method", "keyword"])
    main(["--work", str(work), "evaluate", "--event", CFG, "--method", "keyword", "--reps", "100"])
    out = capsys.readouterr().out
    assert "keyword: critical-error claim rate" in out
    assert (tmp_path / "reports" / "demo_fictional_keyword.json").exists()

    main(["--work", str(work), "dossier", "--event", CFG, "--method", "keyword"])
    dossier = json.loads(capsys.readouterr().out)
    assert dossier["by_date"] and "double_counted_effects" in dossier


def test_import_first_pass_and_recheck_separately(tmp_path, monkeypatch, capsys):
    work = tmp_path / "work"
    build_demo(str(work / "demo_fictional"), CFG)
    monkeypatch.chdir(tmp_path)
    shutil.copytree(Path(__file__).parents[1] / "configs", tmp_path / "configs")
    text = "On February 17, 2030, the primary natural gas supplier to our Cedar plant declared force majeure and " \
           "restricted deliveries; the plant was idle for six days before restarting."
    q = "the plant was idle for six days"
    s = text.index(q)

    def export(path, label):
        res = [{"id": "r1", "from_name": "span", "type": "labels",
                "value": {"start": s, "end": s + len(q), "labels": ["Claim"]}}]
        for k, v in [("cause", "operations"), ("scope", "component"), ("direction", label), ("unit", "days")]:
            res.append({"id": "r1", "from_name": k, "type": "choices", "value": {"choices": [v]}})
        res += [{"id": "r1", "from_name": "value", "type": "textarea", "value": {"text": ["6"]}},
                {"id": "pl", "from_name": "passage_label", "type": "choices", "value": {"choices": ["impact"]}}]
        path.write_text(json.dumps([{"data": {"passage_id": "D06", "text": text},
                                     "annotations": [{"completed_by": 1, "result": res}]}]))
        return str(path)

    main(["--work", str(work), "import-labels", "--event", CFG, "--export", export(tmp_path / "a.json", "loss"),
          "--as", "primary"])
    main(["--work", str(work), "import-labels", "--event", CFG, "--export", export(tmp_path / "b.json", "loss"),
          "--as", "recheck"])
    capsys.readouterr()
    gold = Store(work / "demo_fictional").read("gold")
    assert set(gold["annotator"]) == {"primary", "recheck"} and (gold["annotator"] == "primary").sum() == 1
    main(["--work", str(work), "agreement", "--event", CFG])
    rep = json.loads(capsys.readouterr().out)
    assert rep["n"] == 1 and rep["label_agreement"] == 1.0 and "same person" in rep["comparison"]
