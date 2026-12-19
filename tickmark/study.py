"""Record development choices before results are read. Local provenance, scoped by project."""
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import sqlite3

from . import storage


PRIMARY = "mean_by_decision_date_of_MAE_A_minus_MAE_B_on_paired_T3_predictions"
PLANNED_FIXED_WEIGHT = 0.5


def _now():
    return datetime.now(timezone.utc).isoformat()


def _database(scope):
    scope.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(scope / "research_trials.sqlite3", timeout=30)


@dataclass
class Trial:
    key: str
    classification: str
    attempt: int
    result: dict | None = None


@contextmanager
def track(scope, stage, spec, *, planned_fit=None, weight=None):
    """One row per distinct design, one attempt per call. Killed jobs remain recorded as started."""
    key = storage.digest({"stage": stage, "spec": spec})
    with closing(_database(scope)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS designs (
            id TEXT PRIMARY KEY, stage TEXT NOT NULL, spec TEXT NOT NULL,
            classification TEXT NOT NULL, first_registered TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS attempts (
            id INTEGER PRIMARY KEY, design_id TEXT NOT NULL, started TEXT NOT NULL,
            ended TEXT, status TEXT NOT NULL, result TEXT)""")
        db.execute("CREATE INDEX IF NOT EXISTS attempts_by_design ON attempts(design_id, status)")
        existing = db.execute("SELECT classification FROM designs WHERE id=?", (key,)).fetchone()
        if existing:
            classification = existing[0]
        elif stage == "fit":
            # Historical rows and pre-registry outputs in these locations belong to daily T3.
            target = spec.get("protocol", {}).get("target", "T3")
            prior = db.execute("""SELECT 1 FROM designs
                WHERE COALESCE(json_extract(spec, '$.protocol.target'), 'T3')=? LIMIT 1""",
                               (target,)).fetchone()
            legacy = target == "T3" and any((scope / p).exists() for p in
                                             ("models/runs", "reports", "last_fit.json"))
            classification = "revised_development" if prior or legacy else "registered_initial_development"
        elif stage == "evaluation":
            # A report is eligible for the registered comparison only on the exact saved fit.
            # Close the cursor even when the first of several attempts matches. An unfinished
            # SQLite read statement can keep a shared lock after its connection is closed.
            with closing(db.execute("""SELECT d.spec FROM designs d JOIN attempts a ON d.id=a.design_id
                    WHERE d.id=? AND d.stage='fit' AND d.classification='registered_initial_development'
                    AND a.status='completed' AND a.result=? LIMIT 1""",
                    (planned_fit, storage.encode(spec["fit_identity"]).decode()))) as eligible:
                registered = eligible.fetchone()
            exact_initial = (registered is not None and
                             storage.digest(json.loads(registered[0])["protocol"]) == spec["protocol_id"])
            classification = ("registered_development_comparison"
                              if exact_initial and weight == PLANNED_FIXED_WEIGHT
                              else "exploratory_development")
        else:
            raise ValueError("Unknown study stage")
        db.execute("INSERT OR IGNORE INTO designs VALUES (?, ?, ?, ?, ?)",
                   (key, stage, storage.encode(spec).decode(), classification, _now()))
        attempt = db.execute("INSERT INTO attempts(design_id,started,status) VALUES (?,?,'started')",
                             (key, _now())).lastrowid
    trial = Trial(key, classification, attempt)
    try:
        yield trial
    except BaseException as exc:
        with closing(_database(scope)) as db, db:
            db.execute("UPDATE attempts SET ended=?,status='failed',result=? WHERE id=?",
                       (_now(), type(exc).__name__, attempt))
        raise
    else:
        with closing(_database(scope)) as db, db:
            db.execute("UPDATE attempts SET ended=?,status='completed',result=? WHERE id=?",
                       (_now(), storage.encode(trial.result).decode(), attempt))


def summary(scope):
    path = scope / "research_trials.sqlite3"
    empty = {"fit_designs": 0, "evaluation_designs": 0, "attempts_by_status": {}}
    if not path.exists():
        return empty
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        # Opening status while the first registration transaction is still initializing is valid.
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='designs'").fetchone():
            return empty
        counts = dict(db.execute("SELECT stage, count(*) FROM designs GROUP BY stage"))
        return {"fit_designs": counts.get("fit", 0), "evaluation_designs": counts.get("evaluation", 0),
                "attempts_by_status": dict(db.execute("SELECT status, count(*) FROM attempts GROUP BY status"))}
