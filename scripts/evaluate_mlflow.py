"""Evaluate the candidate validator and log the result as one MLflow run.

Scores the 9 ground-truth fixtures (4 real NEOs, 5 bogus failure modes) and the 195 candidates in
data/fixtures/live_candidates_snapshot.json, then logs metrics, the pass/fail of every target and a
predictions.csv artifact. A run "wins" when every target in TARGETS is met.

    python scripts/evaluate_mlflow.py --run-name baseline --note "unchanged pipeline"
    python scripts/evaluate_mlflow.py --export <run_id>          # writes exports/<run_id>/
    mlflow ui --backend-store-uri sqlite:///mlflow.db             # browse and compare runs
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import warnings
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # keep run output to the results

import mlflow
import numpy as np

from ai.validator import CandidateValidator
from core.models import DetectionStatus
from ingestion.fixtures import get_ground_truth_fixtures, get_live_candidates_snapshot

TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIMENT = "transient-finder-validation"
SHORT_ARC_HOURS = 1.0

# Ground truth for the fixtures: the failure label each one must get (NONE_REAL_CANDIDATE = real).
EXPECTED_MODE = {
    "NEO_APOLLO_REAL_01": "NONE_REAL_CANDIDATE",
    "NEO_PHA_HIGH_RISK_02": "NONE_REAL_CANDIDATE",
    "2026 HX3": "NONE_REAL_CANDIDATE",
    "2026 HY3": "NONE_REAL_CANDIDATE",
    "BOGUS_DIPOLE_001": "DIPOLE_SUBTRACTION_ARTIFACT",
    "BOGUS_SATELLITE_LEO_002": "ARTIFICIAL_SATELLITE_OR_DEBRIS",
    "BOGUS_SPIKE_GHOST_003": "BRIGHT_STAR_DIFFRACTION_GHOST",
    "BOGUS_NOISE_LINK_004": "SPURIOUS_NOISE_LINKAGE",
    "BOGUS_VAR_STAR_005": "STATIONARY_VARIABLE_STAR",
}
TRUE_PHA = {"NEO_PHA_HIGH_RISK_02"}
REJECTED = {DetectionStatus.BOGUS_FALSE_POSITIVE, DetectionStatus.REJECTED_SPACE_DEBRIS}

# metric: (comparison, target)
TARGETS = {
    "pha_recall": (">=", 1.0),
    "bogus_rejected_fraction": (">=", 1.0),
    "failure_label_accuracy": (">=", 1.0),
    "max_bogus_p_real": ("<=", 0.30),
    "brier_score": ("<=", 0.05),
    "short_arc_deferral_rate": (">=", 1.0),
    "rejected_with_score_ge_75": ("<=", 0),
}


def git_state() -> tuple[str, bool]:
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "--short", "HEAD") or "unknown", bool(git("status", "--porcelain", "--untracked-files=no"))


def evaluate(validator: CandidateValidator) -> tuple[dict, list[dict]]:
    rows = []
    for c in get_ground_truth_fixtures():
        rows.append(("fixture", c, validator.validate(c)))
    for c in get_live_candidates_snapshot():
        rows.append(("snapshot", c, validator.validate(c)))

    predictions = [{
        "set": kind,
        "candidate_id": c.candidate_id,
        "expected_mode": EXPECTED_MODE.get(c.candidate_id, ""),
        "status": r.status.value,
        "failure_mode": r.false_positive_diagnostic.mode.value,
        "p_real": round(r.ml_real_probability, 4),
        "confidence_score": round(r.composite_confidence_score, 1),
        "is_pha": r.is_potentially_hazardous,
        "arc_length_hours": c.arc_length_hours,
        "n_observations": c.n_observations,
    } for kind, c, r in rows]

    fx = [(c, r) for kind, c, r in rows if kind == "fixture"]
    snap = [(c, r) for kind, c, r in rows if kind == "snapshot"]
    real = np.array([EXPECTED_MODE[c.candidate_id] == "NONE_REAL_CANDIDATE" for c, _ in fx])
    p = np.array([r.ml_real_probability for _, r in fx])
    bogus = [(c, r) for c, r in fx if EXPECTED_MODE[c.candidate_id] != "NONE_REAL_CANDIDATE"]
    pha = [r for c, r in fx if c.candidate_id in TRUE_PHA]
    short = [r for c, r in snap if c.arc_length_hours < SHORT_ARC_HOURS and not c.is_known_object and r.status not in REJECTED]
    status = Counter(r.status.value for _, r in snap)

    metrics = {
        "pha_recall": sum(r.status == DetectionStatus.POTENTIALLY_HAZARDOUS for r in pha) / len(pha),
        "bogus_rejected_fraction": sum(r.status in REJECTED for _, r in bogus) / len(bogus),
        "failure_label_accuracy": float(np.mean([r.false_positive_diagnostic.mode.value == EXPECTED_MODE[c.candidate_id] for c, r in fx])),
        "max_bogus_p_real": float(p[~real].max()),
        "min_real_p_real": float(p[real].min()),
        "brier_score": float(np.mean((p - real) ** 2)),
        "short_arc_candidates": len(short),
        "short_arc_deferral_rate": (sum(r.status == DetectionStatus.AMBIGUOUS_FOLLOW_UP_REQUIRED for r in short) / len(short)) if short else 1.0,
        "rejected_with_score_ge_75": sum(r.status in REJECTED and r.composite_confidence_score >= 75.0 for _, _, r in rows),
        "snapshot_followup": status.get(DetectionStatus.AMBIGUOUS_FOLLOW_UP_REQUIRED.value, 0),
        "snapshot_validated": status.get(DetectionStatus.VALIDATED_NEO.value, 0),
        "snapshot_rejected": sum(status.get(s.value, 0) for s in REJECTED),
        "snapshot_pha": status.get(DetectionStatus.POTENTIALLY_HAZARDOUS.value, 0),
        "snapshot_distinct_p_real": len({round(r.ml_real_probability, 4) for _, r in snap}),
    }
    return metrics, predictions


def target_met(metric: str, value: float) -> bool:
    op, target = TARGETS[metric]
    return value >= target if op == ">=" else value <= target


def log_run(run_name: str, note: str) -> None:
    validator = CandidateValidator()
    metrics, predictions = evaluate(validator)
    commit, dirty = git_state()
    met = {m: target_met(m, metrics[m]) for m in TARGETS}

    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name, description=note) as run:
        mlflow.log_params({
            "git_commit": commit,
            "uncommitted_changes": dirty,
            "classifier": type(validator.ml_classifier.pipeline.steps[-1][1]).__name__,
            "short_arc_hours": SHORT_ARC_HOURS,
            "n_fixtures": len(EXPECTED_MODE),
            "n_snapshot": sum(p["set"] == "snapshot" for p in predictions),
        })
        mlflow.log_metrics(metrics)
        mlflow.log_metrics({f"target_met_{m}": float(v) for m, v in met.items()})
        mlflow.set_tags({"targets_met": str(all(met.values())).lower(), "targets_passed": f"{sum(met.values())}/{len(met)}"})
        mlflow.log_dict(TARGETS, "targets.json")
        mlflow.log_text(to_csv(predictions), "predictions.csv")

    print(f"\nrun {run.info.run_id}  ({run_name})  commit {commit}{' + uncommitted changes' if dirty else ''}")
    for m, (op, target) in TARGETS.items():
        print(f"  {'PASS' if met[m] else 'FAIL'}  {m:28} {metrics[m]:>8.4g}   target {op} {target}")
    print(f"  snapshot routing: validated {metrics['snapshot_validated']}, follow-up {metrics['snapshot_followup']}, "
          f"rejected {metrics['snapshot_rejected']}, PHA {metrics['snapshot_pha']}")
    print(f"  => {'ALL TARGETS MET' if all(met.values()) else f'{sum(met.values())}/{len(met)} targets met'}\n")


def to_csv(rows: list[dict]) -> str:
    import io
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def export_run(run_id: str) -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    run = mlflow.get_run(run_id)
    out = ROOT / "exports" / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps({
        "run_id": run_id,
        "run_name": run.info.run_name,
        "tags": {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")},
        "params": run.data.params,
        "metrics": run.data.metrics,
    }, indent=2))
    mlflow.artifacts.download_artifacts(run_id=run_id, dst_path=str(out))
    print(f"exported run {run_id} ({run.info.run_name}) to {out}")
    for f in sorted(out.iterdir()):
        print(f"  {f.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", help="log a new run with this name")
    ap.add_argument("--note", default="", help="what changed in this run")
    ap.add_argument("--export", metavar="RUN_ID", help="export a run's metrics, params and predictions")
    args = ap.parse_args()
    if args.export:
        export_run(args.export)
    elif args.run_name:
        log_run(args.run_name, args.note)
    else:
        ap.error("give --run-name or --export")
