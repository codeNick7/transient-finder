"""H2: what every filter removes, and which REAL objects it would lose (amendment H2: "target:
none lost, and any loss reported, not hidden"); braai's separation of truth from the rest.

The non-truth population is NOT all bogus (it contains uncatalogued real sources), so braai's
AUC here is a lower bound on its true real/bogus discrimination; it is reported as
'truth vs rest', never as 'precision'."""
import sqlite3

import numpy as np

from transient_finder.filtering.filters import FILTER_NAMES


def auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    """ROC area = P(score_pos > score_neg) + 0.5 P(equal) (Mann-Whitney U / n_pos n_neg)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if pos.size == 0 or neg.size == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(allv.size)
    ranks[order] = np.arange(1, allv.size + 1)
    for v in np.unique(allv):                       # average ranks of ties
        tie = allv == v
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    u = ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2
    return float(u / (pos.size * neg.size))


def filter_report(conn: sqlite3.Connection, campaign_id: int, truth: dict[int, str]) -> dict:
    rows = conn.execute("SELECT c.id, c.rejection_reason, c.trail_candidate, c.rb_score FROM candidates c "
                        "JOIN jobs j ON j.id = c.job_id WHERE j.campaign_id = ?", (campaign_id,)).fetchall()
    filtered = [r for r in rows if r["rejection_reason"] is not None]
    n = len(filtered)
    reasons = {r["id"]: set(filter(None, r["rejection_reason"].split(";"))) for r in filtered}
    report = {"candidates": len(rows), "filtered": n, "truth_total": len(truth),
              "truth_not_filtered_yet": sorted(i for i in truth if i not in reasons),
              "passed": sum(1 for r in filtered if not reasons[r["id"]]),
              "trail_candidates": sum(r["trail_candidate"] for r in filtered),
              "per_filter": {}}
    for name in FILTER_NAMES:
        hit = [i for i, rs in reasons.items() if name in rs]
        only = [i for i, rs in reasons.items() if rs == {name}]
        report["per_filter"][name] = {
            "removed": len(hit), "removed_fraction": round(len(hit) / n, 4) if n else None,
            "removed_only_by_this_filter": len(only),
            "truth_lost": sorted({f"{truth[i]} (cand {i})" for i in hit if i in truth})}
    report["truth_passed"] = sum(1 for i in truth if i in reasons and not reasons[i])
    report["truth_lost"] = sorted(f"{truth[i]} (cand {i}): {';'.join(sorted(reasons[i]))}" for i in truth
                                  if i in reasons and reasons[i])
    report["truth_trail_candidates"] = sorted(f"{truth[i]} (cand {i})" for i in truth
                                              if any(r["id"] == i and r["trail_candidate"] for r in filtered))

    scores = {r["id"]: r["rb_score"] for r in rows if r["rb_score"] is not None}
    pos = np.array([scores[i] for i in truth if i in scores])
    neg_all = np.array([s for i, s in scores.items() if i not in truth])
    passed_ids = {i for i, rs in reasons.items() if not rs}
    neg_passed = np.array([s for i, s in scores.items() if i not in truth and i in passed_ids])
    report["braai"] = {
        "scored": len(scores), "truth_scored": int(pos.size),
        "auc_truth_vs_all_rest": auc(pos, neg_all),
        "auc_truth_vs_rest_after_filters": auc(pos, neg_passed),
        "truth_score_quantiles_10_50_90": None if not pos.size else [round(float(q), 4) for q in np.percentile(pos, [10, 50, 90])],
        "at_threshold": {str(t): {"truth_kept": int((pos >= t).sum()), "rest_kept": int((neg_all >= t).sum()),
                                  "rest_after_filters_kept": int((neg_passed >= t).sum())} for t in (0.1, 0.5, 0.65)},
    }
    return report


def linking_report(conn: sqlite3.Connection, campaign_id: int, truth: dict[int, str], min_points: int = 3) -> dict:
    """A6 acceptance: per night and truth object, was it linkable (>= min_points H1-passed
    detections) and linked (a nightly tracklet holding >= min_points of them, and nothing else
    of another object)? Tracklets with no truth member are 'unmatched' - NOT necessarily false
    (uncatalogued or fainter real objects), reported as an upper bound on false tracklets. Arcs:
    which objects' nightly tracklets were chained."""
    rows = conn.execute("SELECT c.id, c.night, c.rejection_reason FROM candidates c JOIN jobs j ON j.id = c.job_id "
                        "WHERE j.campaign_id = ? AND c.id IN (%s)" % ",".join(map(str, truth) or ["-1"]),
                        (campaign_id,)).fetchall()
    tr = conn.execute("SELECT * FROM tracklets WHERE campaign_id = ?", (campaign_id,)).fetchall()
    members = {t["id"]: {r[0] for r in conn.execute("SELECT candidate_id FROM tracklet_members WHERE tracklet_id = ?",
                                                    (t["id"],))} for t in tr}
    scores = {r["tracklet_id"]: r for r in conn.execute(
        "SELECT * FROM tracklet_scores WHERE tracklet_id IN (%s)" % ",".join(str(t["id"]) for t in tr) if tr else "SELECT * FROM tracklet_scores WHERE 0")}
    per = {}
    for r in rows:
        key = (truth[r["id"]], r["night"])
        e = per.setdefault(key, {"detections": 0, "passed": [], "tracklets": []})
        e["detections"] += 1
        if r["rejection_reason"] == "":
            e["passed"].append(r["id"])
    out = {"objects": {}, "tracklets_total": sum(t["kind"] == "intra_night" for t in tr)}
    matched = set()
    for (name, night), e in sorted(per.items()):
        linkable = len(e["passed"]) >= min_points
        best = None
        for t in tr:
            if t["kind"] != "intra_night" or t["night"] != night:
                continue
            hit = members[t["id"]] & set(e["passed"])
            if len(hit) >= min_points and (best is None or len(hit) > best[1]):
                best = (t["id"], len(hit), len(members[t["id"]]))
        if best:
            matched.add(best[0])
        s = scores.get(best[0]) if best else None
        out["objects"][f"{name} {night}"] = {
            "detections": e["detections"], "passed_h1": len(e["passed"]), "linkable": linkable,
            "linked": bool(best), "tracklet": None if not best else {"id": best[0], "truth_points": best[1], "points": best[2],
                                                                     "digest2_neo": None if s is None else s["neo_score"],
                                                                     "digest2_top": None if s is None else s["top_class"]}}
    objs = out["objects"].values()
    out["linkable"] = sum(o["linkable"] for o in objs)
    out["linked_of_linkable"] = sum(o["linked"] and o["linkable"] for o in objs)
    out["unmatched_tracklets"] = sorted(t["id"] for t in tr if t["kind"] == "intra_night" and t["id"] not in matched
                                        and not (members[t["id"]] & set(truth)))
    out["arcs"] = []
    for t in tr:
        if t["kind"] != "arc":
            continue
        names = sorted({truth[c] for c in members[t["id"]] if c in truth})
        s = scores.get(t["id"])
        nights = [r[0] for r in conn.execute("SELECT n.night FROM tracklet_links l JOIN tracklets n ON n.id = l.tracklet_id "
                                             "WHERE l.arc_id = ? ORDER BY l.position", (t["id"],))]
        out["arcs"].append({"id": t["id"], "nights": nights, "truth_objects": names, "points": len(members[t["id"]]),
                            "digest2_neo": None if s is None else s["neo_score"], "digest2_top": None if s is None else s["top_class"]})
    return out
