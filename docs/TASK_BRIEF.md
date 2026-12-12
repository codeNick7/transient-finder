# Transient-Finder: fixing candidate scoring and routing

## 1. The app today

Transient-Finder checks unconfirmed near-Earth object (NEO) candidates, such as those on NASA JPL
Scout and the Minor Planet Center's NEO Confirmation Page, and decides what each one is.

```
 candidate ──► heuristic score (0–100) ─┐
          ──► ML real/bogus  P(Real)   ─┼─► routing ──► VALIDATED_NEO / POTENTIALLY_HAZARDOUS /
          ──► false-positive analyzer  ─┘               FOLLOW-UP / MAIN BELT / REJECTED
              (names the failure mode)
```

Results are shown in a Streamlit dashboard.

**Data used here**

| Data | What it is | What it tells us |
|---|---|---|
| `live_candidates_snapshot.json` | 195 real candidates captured from Scout (96) and NEOCP (99) | How the app routes real data (no true labels) |
| 9 ground-truth fixtures | 4 real NEOs (1 hazardous) and 5 bogus, one per failure mode | Whether scores and labels are correct |

## 2. The problem

| Symptom | Seen | Why it matters |
|---|---|---|
| Every bogus fixture scores P(Real) = 0.9998 | all 9 fixtures and all 195 candidates get the same value | The ML score carries no information |
| `BOGUS_SPIKE_GHOST_003` gets the wrong failure label | labelled a subtraction dipole, not a glare ghost | Wrong root cause, wrong fix upstream |
| 0 of 195 candidates go to follow-up | short arcs (minutes long) are marked validated | Orbits from a few minutes of data aren't reliable |
| 6 rejected candidates keep scores ≥ 75 | "rejected" shown with 75–87 % confidence | Contradicts itself on the dashboard |

## 3. Objective

Find the root causes, try competing fixes, and keep the one that meets **every** target:

| Target | Value | Why |
|---|---|---|
| PHA recall | = 1.0 | A fix must never hide a hazardous asteroid |
| Bogus fixtures rejected | 5 of 5 | No false positives on known artefacts |
| Failure labels correct | 9 of 9 | Includes the glare ghost |
| Highest P(Real) on a bogus fixture | ≤ 0.30 | The ML score must separate bogus from real |
| Brier score (fixtures) | ≤ 0.05 | Probabilities must be calibrated, not just ranked |
| Short-arc candidates (< 1 h) deferred to follow-up | 100 % | Too little data to confirm |
| Rejected candidates scoring ≥ 75 | 0 | Score must agree with the decision |

The targets are fixed before any change is made.

## 4. Approach

1. **Review the baseline in MLflow.** It has metrics, pass/fail per target and every prediction.
2. **Diagnose in Streamlit.** Look up the failing fixture, then add a routing view for all 195 candidates.
3. **Fix and log a run.** Every fix attempt is evaluated by the same script and logged to MLflow.
4. **Compare runs** against the targets, and look again where a target still fails.
5. **Fix again** until one run meets every target.
6. **Validate and deliver:** tests for each fix, then export the winning run.

**MLflow** keeps every attempt: code version, metrics and predictions. Fixes are compared side by
side instead of from memory, and the winner is exported as evidence.

## 5. How the app will change

| Area | Before | After |
|---|---|---|
| ML real/bogus score | Same value for everything | Graded; bogus low, real high |
| Failure labels | Glare ghost labelled as dipole | Each failure mode labelled correctly |
| Routing | Short arcs validated | Short arcs sent to follow-up |
| Rejected scores | Can stay high | Kept below the rejection threshold |
| Dashboard | No overall routing view | New **Snapshot Routing Audit** view |

Files changed: `ai/validator.py`, `ai/false_positive_analyzer.py`, `ai/ml_classifier.py`,
`ui/app.py`, plus a new `tests/test_routing_fixes.py`.

## 6. Deliverables

- Updated pipeline files and the new dashboard view
- New regression tests, with the whole suite passing
- MLflow runs for each attempt, and the winning run exported: metrics, parameters and predictions

## 7. Limits

- The ML model trains on synthetic examples, so fixing the training data is part of the work.
- 9 fixtures is a small truth set: the targets show the fixes work, not how the model does at scale.
- The 195 snapshot candidates have no true labels, so they measure routing, not accuracy.
