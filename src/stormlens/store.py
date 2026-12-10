"""DuckDB-backed project store (one file per event under work/<event_id>/), plus the gold-label lock."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from . import codebook
from .schema import SCHEMA_VERSION, PassageAnnotation, schema_hash


class Store:
    def __init__(self, workdir: str | Path):
        self.dir = Path(workdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "stormlens.duckdb"

    def con(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.path))

    def write(self, table: str, df: pd.DataFrame, mode: str = "replace") -> None:
        df = df.copy()
        for c in df.columns:  # nested python objects -> JSON text
            if df[c].map(lambda v: isinstance(v, (list, dict))).any():
                df[c] = df[c].map(lambda v: json.dumps(v, default=str) if isinstance(v, (list, dict)) else v)
        with self.con() as con:
            con.register("incoming", df)
            if mode == "replace":
                con.execute(f'CREATE OR REPLACE TABLE "{table}" AS SELECT * FROM incoming')
            else:
                exists = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?",
                                     [table]).fetchone()[0]
                if exists:
                    con.execute(f'INSERT INTO "{table}" BY NAME SELECT * FROM incoming')
                else:
                    con.execute(f'CREATE TABLE "{table}" AS SELECT * FROM incoming')

    def read(self, table: str) -> pd.DataFrame:
        with self.con() as con:
            return con.execute(f'SELECT * FROM "{table}"').df()

    def has(self, table: str) -> bool:
        if not self.path.exists():
            return False
        with self.con() as con:
            return bool(con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?",
                                    [table]).fetchone()[0])

    # -- gold lock ------------------------------------------------------------
    def freeze_gold(self, annotations: list[PassageAnnotation], sample: pd.DataFrame, who: str) -> dict:
        lock_path = self.dir / f"gold_lock_{who}.json"
        if lock_path.exists():
            raise ValueError(f"{who} labels are already frozen; record changes as adjudications instead")
        ids = set(sample["passage_id"])
        got = {a.passage_id for a in annotations}
        if who == "primary" and got != ids:  # every sampled passage needs a first-pass label
            raise ValueError(f"primary labels must cover the sample exactly (missing {len(ids - got)}, "
                             f"extra {len(got - ids)})")
        payload = sorted((a.model_dump(mode="json") for a in annotations), key=lambda a: a["passage_id"])
        lock = {"who": who, "frozen_at": datetime.now(timezone.utc).isoformat(), "schema_version": SCHEMA_VERSION,
                "schema_hash": schema_hash(), "rules_hash": codebook.rules_hash(),
                "sample_hash": _hash(sorted(sample["passage_id"] + "|" + sample["text"])),
                "labels_hash": _hash(payload), "labels": payload}
        lock_path.write_text(json.dumps(lock, indent=1))
        return {k: v for k, v in lock.items() if k != "labels"}

    def load_gold(self, who: str = "primary", adjudicated: bool = False) -> dict[str, PassageAnnotation]:
        lock = json.loads((self.dir / f"gold_lock_{who}.json").read_text())
        if _hash(lock["labels"]) != lock["labels_hash"]:
            raise ValueError("gold lock was edited")
        if lock["rules_hash"] != codebook.rules_hash() or lock["schema_hash"] != schema_hash():
            raise ValueError("codebook or schema changed after freezing; evaluate with the original version")
        gold = {a["passage_id"]: PassageAnnotation.model_validate(a) for a in lock["labels"]}
        if adjudicated:
            log = self.dir / "adjudications.jsonl"
            for line in (log.read_text().splitlines() if log.exists() else []):
                rec = json.loads(line)
                if not rec.get("reason") or not rec.get("initials"):
                    raise ValueError("every adjudication needs a reason and initials")
                gold[rec["passage_id"]] = PassageAnnotation.model_validate(rec["new"])
        return gold


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()
