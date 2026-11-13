# Plan 2026-11-13 — Tests for the "NEOs ZTF did not report" (JPL-truth) re-validation path, doc reconciliation

User request (2026-11-12/13): fix the plan docs' progress status; add dedicated tests for the
recently added newly-discovered-asteroid re-validation (5 recent NEOs ZTF did not report, truth =
JPL Horizons at each frame's mid-exposure); run the tests; commit (the user pushes).

## Gap found (2026-11-12, by reading tests/ and the code)

No test imported `scripts/select_revalidation_targets.py`, `scripts/seed_revalidation.py` or
`scripts/revalidate.py`. `horizons_client.positions` (Horizons returns rows sorted by time, the
client maps them back to request order - a recorded quirk) and `ephemeris_range` /
`parse_csv_ephemeris` had no test. `assess_neo` was tested only with MPC-style truth.

## TODO

- [x] D1 Doc reconciliation: review T1–T9 ticked with amendment pointers; amendment status line
      and A5 header; implementation_plan risk #16, Phase 3 gap, Phase 5 items, A8.4 pointer.
- [x] T1 `tests/unit/test_horizons_client.py` (HTTP faked at `requests.get`):
      - `positions()` asks Horizons in time order and returns rows in the REQUEST order;
      - row-count mismatch and "no ephemeris" raise `ValueError`;
      - `parse_csv_ephemeris` finds columns by header name, `n.a.` -> None.
- [x] T2 `tests/scripts/test_revalidation_neo_jpl.py` (Horizons + IRSA faked at the client functions):
      - `jpl_frames_for_night`: keeps only frames inside the ephemeris span, on the footprint, passing
        ZTF quality; RA interpolated across 360/0 (wraparound) correctly; second-pass IRSA queries
        add new frames without duplicates; output sorted by time;
      - `neo_jpl_plan`: truth file = Horizons position at each frame's mid-exposure (JD = MJD +
        2400000.5), the night's V mag, obscode JPL; cones within +-20 min clipped to the night;
      - end to end: that truth file + a temp DB -> `assess_neo` recovered / astrometry; a frame whose
        epoch is > 60 s off -> not observable; `revalidate.jpl_positions` maps rows to jobs and records
        (never drops) a Horizons error.
- [x] T3 Mutation checks: each new test fails on a deliberate break of the code it guards.
- [x] T4 Full offline suite green (baseline per README: 375).
- [x] T5 Commit (docs + tests + `docs/research/pi_arm_deployment_feasibility.md`). User pushes.

## Progress log
- 2026-11-12: gap analysis and D1 done.
- 2026-11-13: T1 `tests/unit/test_horizons_client.py` (5 tests) and T2
  `tests/scripts/test_revalidation_neo_jpl.py` (5 tests) written; all pass first run.
- 2026-11-13: T3 mutation check, 12 deliberate breaks (each file restored from a backup after):
  11 caught. Survivor: `parse_csv_ephemeris` header match `startswith` -> `in` - equivalent on
  Horizons' real column order (`DEC` precedes `d(DEC)/dt`), so not a test gap.
- 2026-11-13: T4 full offline suite: 385 passed (375 + 10 new), 8 deselected (live).
- Noted, not changed (existing code, outside this task): `seed_revalidation.py` uses deprecated
  `datetime.utcnow()`; `jpl_frames_for_night` adds a unitless `1` to a Time (astropy
  TimeDeltaMissingUnitWarning, means days - correct today). The JPL truth file's magnitude is
  Horizons V while ours is ZTF g/r/i, so the `photometry` check compares V with r unconverted
  (digest2's own table: r is V+0.23) - a possible ~0.2-0.4 mag bias for these 5 objects, left
  for the user to decide.
