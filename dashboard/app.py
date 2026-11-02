"""Transient Finder review dashboard (amendment A8). Every tab is filtered by the selected campaign
(A8.5). Data queries live in dashboard/data.py (unit-tested), image helpers in dashboard/display.py.

Tabs: Progress | Movers (within-night + cross-night) | Stationary transients | Satellites |
Review queue (H3) | Candidates (lookup + browse) | Re-validation (40 published objects, all campaigns)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import streamlit as st
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from PIL import Image
from streamlit_autorefresh import st_autorefresh

from transient_finder import config as config_module
from transient_finder import db, labels
from transient_finder.classification.cutouts import extract_cutout
from transient_finder.streaks.detect import footprint

from dashboard import data
from dashboard.display import (blink_gif, cutout_local_position, draw_line, fill_masked, mark_position,
                               normalize_for_display)

st.set_page_config(page_title="Transient Finder", layout="wide")
STRIP_CUTOUT_SIZE = 201          # px: wide enough to see a mover shift against the stars within a night
TRIPLET_SIZE = 63                # braai's cutout size
THUMB_FACTOR = 4                 # satellite tab: 3072 px frame shown at 1/4 scale


@st.cache_resource
def get_config():
    return config_module.load_config()


def get_connection():
    conn = db.get_connection(get_config()["database"]["path"])
    db.init_schema(conn)
    return conn


@st.cache_data(max_entries=6, show_spinner=False)
def load_image(path: str) -> np.ndarray:
    return fits.getdata(path).astype(np.float32)


@st.cache_data(max_entries=12, show_spinner=False)
def load_header(path: str):
    return fits.getheader(path)


def capture_time(mjd: float | None) -> str:
    """Mid-exposure UTC (amendment T2) - the one epoch convention used everywhere."""
    return "unknown time" if mjd is None else Time(mjd, format="mjd", scale="utc").iso[:19] + " UTC"


def streak_mask(conn, job_id: int, cx: float, cy: float, size: int) -> np.ndarray:
    """Pixels of the cutout (centred on FITS cx, cy) that lie on this frame's satellite streaks (S4)."""
    half = size // 2
    ox, oy = int(round(cx)) - 1 - half, int(round(cy)) - 1 - half
    mask = np.zeros((size, size), dtype=bool)
    for s in data.frame_streaks(conn, job_id):
        local = {"x0": s["x0"] - ox, "y0": s["y0"] - oy, "x1": s["x1"] - ox, "y1": s["y1"] - oy}
        mask |= footprint((size, size), local, (s["width_fwhm_px"] or 4.0) / 2 + 6.0)
    return mask


def triplet(cols, row) -> None:
    for col, key, name in zip(cols, ("science_image_path", "template_image_path", "diff_image_path"),
                              ("science", "template", "difference")):
        try:
            col.image(normalize_for_display(extract_cutout(load_image(row[key]), row["x_image"], row["y_image"], TRIPLET_SIZE)),
                      caption=name)
        except Exception as exc:  # display only: show the reason, never hide it
            col.write(f"{name}: {exc}")


def candidate_caption(row) -> str:
    rb = "—" if row["rb_score"] is None else f"{row['rb_score']:.3f}"
    return (f"**id {row['id']}** · {capture_time(row['epoch_mid_mjd'])} · {row['filtercode']} · mag {row['mag_auto']:.2f}"
            f"{' (unreliable)' if row['photometry_unreliable'] else ''} · braai {rb} · filters: "
            f"{'passed' if row['rejection_reason'] == '' else (row['rejection_reason'] or 'not run')}"
            f"{' · TRAIL' if row['trail_candidate'] else ''} · {row['match_status'] or 'not cross-referenced'}"
            f"{' · auto ' + row['auto_label'] if row['auto_label'] else ''} · your label: {row['label'] or '—'}")


def label_buttons(conn, row, key_prefix: str) -> None:
    b1, b2 = st.columns(2)
    if b1.button("Approve (real)", key=f"{key_prefix}_a_{row['id']}"):
        data.label_candidate(conn, row["id"], "approved")
        st.rerun()
    if b2.button("Reject (bogus)", key=f"{key_prefix}_r_{row['id']}"):
        data.label_candidate(conn, row["id"], "rejected")
        st.rerun()


st.title("Transient Finder")
conn = get_connection()
camps = data.campaigns(conn)
if not camps:
    st.info("No campaigns yet - seed one with scripts/seed_jobs.py.")
    st.stop()
by_name = {f"{c['name']}  ({c['start_utc'][:10]} → {c['end_utc'][:10]})": c for c in camps}
campaign = by_name[st.sidebar.selectbox("Campaign", list(by_name))]
st.sidebar.caption(f"Window {campaign['start_utc']} → {campaign['end_utc']} UTC. Everything shown is from frames in this window.")

tab_progress, tab_movers, tab_stationary, tab_sat, tab_queue, tab_cand, tab_reval = st.tabs(
    ["Progress", "Movers", "Stationary transients", "Satellites", "Review queue", "Candidates", "Re-validation"])

with tab_progress:
    if st.checkbox("Auto-refresh (10 s)", value=False, key="autorefresh"):
        st_autorefresh(interval=10_000, key="progress_autorefresh")
    p = data.progress(conn, campaign["id"])
    for title, key in (("Frames", "jobs"), ("Candidates", "candidates"), ("Cross-reference", "match_status"),
                       ("Tracklets", "tracklets"), ("Satellite streaks", "streaks"), ("Pipeline runs", "runs")):
        st.subheader(title)
        if p[key]:
            st.table(p[key])
        else:
            st.write("none")

with tab_movers:
    kind = st.radio("Kind", ["within-night tracklets", "cross-night arcs"], horizontal=True, key="mv_kind")
    conf = st.selectbox("Confidence", ["high", "low", "all"], key="mv_conf",
                        help="high = at least 2 detections braai calls real (measured: all real Phaethon/Philippina tracklets)")
    rows = data.tracklets(conn, campaign["id"], "intra_night" if kind.startswith("within") else "arc", None if conf == "all" else conf)
    if not rows:
        st.info("No tracklets of this kind for this campaign.")
    else:
        def tlabel(t):
            speed = "" if t["ra_rate_arcsec_h"] is None else f" · {np.hypot(t['ra_rate_arcsec_h'], t['dec_rate_arcsec_h']):.0f}\"/h"
            return (f"#{t['id']} · {t['night']} · {t['n']} det{speed} · digest2 NEO {t['neo_score'] if t['neo_score'] is None else round(t['neo_score'])}"
                    f" ({t['top_class']}) · {t['confidence']}")
        chosen = {tlabel(t): t for t in rows}
        t = chosen[st.selectbox("Tracklet", list(chosen), key="mv_pick")]
        members = data.tracklet_members(conn, t["id"])
        if kind.startswith("within"):
            st.caption("Science images centred on ONE fixed sky position (the tracklet's mid-time position): background stars stay "
                       "put, the mover shifts. Red circle = this frame's detection; red line = fitted trail. Satellite streak "
                       "pixels are filled with background here (shown in the Satellites tab).")
            cols, gif_frames = st.columns(len(members)), []
            for col, m in zip(cols, members):
                try:
                    sci = load_image(m["science_image_path"])
                    px, py = (float(v) for v in WCS(load_header(m["science_image_path"])).wcs_world2pix(t["ra_mid"], t["dec_mid"], 1))
                    cut = fill_masked(extract_cutout(sci, px, py, STRIP_CUTOUT_SIZE), streak_mask(conn, m["job_id"], px, py, STRIP_CUTOUT_SIZE))
                    lx, ly = cutout_local_position(px, py, STRIP_CUTOUT_SIZE, m["x_image"], m["y_image"])
                    img = mark_position(normalize_for_display(cut), lx, ly, radius=8)
                    if m["trail_length_px"]:
                        u = np.array([np.cos(np.radians(m["trail_theta_deg"])), np.sin(np.radians(m["trail_theta_deg"]))]) * m["trail_length_px"] / 2
                        draw_line(img, lx - u[0], ly - u[1], lx + u[0], ly + u[1])
                    gif_frames.append(np.asarray(img))
                    col.image(img, caption=f"{capture_time(m['epoch_mid_mjd'])} {m['filtercode']}")
                except Exception as exc:
                    col.write(f"failed: {exc}")
            if len(gif_frames) > 1:
                st.image(blink_gif(gif_frames), caption="blink")
        else:
            nights = data.arc_nights(conn, t["id"])
            st.caption("One column per night (the object moves degrees between nights, so each night is centred on its own "
                       "detection; the arc's link quality is the mismatch at the midpoint time, shown under each night).")
            cols = st.columns(len(nights))
            for col, n in zip(cols, nights):
                first = data.tracklet_members(conn, n["id"])[0]
                try:
                    cut = extract_cutout(load_image(first["science_image_path"]), first["x_image"], first["y_image"], STRIP_CUTOUT_SIZE)
                    col.image(mark_position(normalize_for_display(cut), STRIP_CUTOUT_SIZE // 2, STRIP_CUTOUT_SIZE // 2, radius=8),
                              caption=f"{n['night']} · {n['n']} det")
                except Exception as exc:
                    col.write(f"failed: {exc}")
        st.subheader("Detections")
        for m in members:
            c1, c2, c3, info = st.columns([1, 1, 1, 3])
            triplet((c1, c2, c3), m)
            with info:
                st.markdown(candidate_caption(m))
                label_buttons(conn, m, "mv")

with tab_stationary:
    st.caption("H1-passed detections that recur at the same position (within a night proven stationary, grouped across the "
               "campaign within 1.5\") and have no Gaia star there: candidate variable or explosive transients.")
    groups = data.stationary_groups(conn, campaign["id"])
    if not groups:
        st.info("No stationary transient candidates in this campaign.")
    else:
        opts = {f"RA {g[0]['ra']:.5f} Dec {g[0]['dec']:+.5f} · {len(g)} detections · nights {len({r['night'] for r in g})}": g for g in groups}
        g = opts[st.selectbox("Position", list(opts), key="st_pick")]
        st.line_chart({"mag": [r["mag_auto"] for r in g]})
        cols = st.columns(min(len(g), 8))
        for col, r in zip(cols, g[:8]):
            col.image(normalize_for_display(extract_cutout(load_image(r["diff_image_path"]), r["x_image"], r["y_image"], 63)),
                      caption=f"{capture_time(r['epoch_mid_mjd'])}")

with tab_sat:
    rows = data.streaks(conn, campaign["id"])
    if not rows:
        st.info("No satellite/aircraft/meteor streaks detected in this campaign.")
    else:
        opts = {f"#{s['id']} · {s['night']} {s['filtercode']} · {s['length_px']:.0f} px · {s['identified_name'] or s['ident_status'] or 'not identified yet'}"
                f" · {s['user_label'] or 'unconfirmed'}": s for s in rows}
        s = opts[st.selectbox("Streak", list(opts), key="sat_pick")]
        try:
            sci = load_image(s["raw_fits_path"])
            small = normalize_for_display(sci[::THUMB_FACTOR, ::THUMB_FACTOR])
            img = Image.fromarray(np.stack([small] * 3, axis=-1))
            f = THUMB_FACTOR
            draw_line(img, (s["x0"] - 1) / f, (s["y0"] - 1) / f, (s["x1"] - 1) / f, (s["y1"] - 1) / f, color=(255, 60, 60), width=3)
            if s["pred_track_json"]:
                # polyline through the predicted positions ACROSS the frame (only there is the TPV distortion valid)
                w = WCS(load_header(s["raw_fits_path"]))
                pts = np.array(json.loads(s["pred_track_json"]))
                px, py = w.wcs_world2pix(pts[:, 0], pts[:, 1], 0)
                ok = np.isfinite(px) & np.isfinite(py)
                xy = list(zip(px[ok] / f, py[ok] / f))
                for (ax, ay), (bx, by) in zip(xy, xy[1:]):
                    draw_line(img, ax, ay, bx, by, color=(60, 220, 60), width=1)
            st.image(img.transpose(Image.FLIP_TOP_BOTTOM),
                     caption="original science image (north up for ZTF quadrants is not guaranteed) · red: detected streak · "
                             "green: predicted track of the identified satellite over the exposure")
        except Exception as exc:
            st.write(f"image failed: {exc}")
        st.markdown(f"**{s['identified_name'] or 'unidentified'}** (NORAD {s['identified_norad'] or '—'}) · status "
                    f"{s['ident_status']} · cross-track {'' if s['ident_offset_arcsec'] is None else round(s['ident_offset_arcsec'] / 60, 2)}' · "
                    f"direction diff {s['ident_angle_diff_deg'] if s['ident_angle_diff_deg'] is None else round(s['ident_angle_diff_deg'], 2)}° · "
                    f"source {s['source']} · {s['ident_detail'] or ''}")
        c1, c2, c3 = st.columns([1, 1, 2])
        if c1.button("Confirm", key=f"sat_ok_{s['id']}"):
            data.label_streak(conn, s["id"], "confirmed")
            st.rerun()
        if c2.button("Not a satellite", key=f"sat_no_{s['id']}"):
            data.label_streak(conn, s["id"], "not_satellite")
            st.rerun()
        other = c3.text_input("Relabel as (name / aircraft / meteor)", key=f"sat_rel_{s['id']}")
        if other and c3.button("Save label", key=f"sat_save_{s['id']}"):
            data.label_streak(conn, s["id"], other.strip())
            st.rerun()

with tab_queue:
    a = labels.agreement(conn)
    st.caption(f"Stratified review sample (H3). Your labels vs automatic labels so far: {a['reviewed_with_auto_label']} reviewed, "
               f"agreement {a['agreement']}. Matrix: {a['matrix'] or '—'}")
    only_open = st.checkbox("Only unlabelled", value=True, key="q_open")
    rows = data.review_queue(conn, campaign["id"], only_open)
    if not rows:
        st.info("Review queue is empty for this campaign (build it with scripts/auto_label.py).")
    else:
        page = st.number_input("Page", min_value=1, max_value=max(1, (len(rows) + 9) // 10), value=1, key="q_page")
        for r in rows[(page - 1) * 10: page * 10]:
            c1, c2, c3, info = st.columns([1, 1, 1, 3])
            triplet((c1, c2, c3), r)
            with info:
                st.markdown(f"stratum **{r['stratum']}** · " + candidate_caption(r))
                label_buttons(conn, r, "q")
            st.divider()

with tab_cand:
    cid = st.number_input("Candidate id", min_value=0, value=0, step=1, key="c_id")
    if cid:
        r = data.candidate(conn, int(cid))
        if r is None:
            st.warning("No such candidate.")
        else:
            c1, c2, c3, info = st.columns([1, 1, 1, 3])
            triplet((c1, c2, c3), r)
            with info:
                st.markdown(candidate_caption(r))
                st.json({k: r[k] for k in ("nbad", "nneg", "sumrat", "snr", "elong", "fwhm", "trail_len_ratio", "mindedge",
                                          "n_cr", "bright_star_g", "bright_star_sep_arcsec", "match_detail", "auto_label_reason")
                         if k in r.keys()})
                label_buttons(conn, r, "c")
    st.subheader("Browse: H1-passed candidates by braai score")
    page = st.number_input("Page", min_value=1, value=1, key="c_page")
    rows = conn.execute("""SELECT c.* FROM candidates c JOIN jobs j ON j.id = c.job_id WHERE j.campaign_id = ? AND c.rejection_reason = ''
                           AND c.rb_score IS NOT NULL ORDER BY c.rb_score DESC LIMIT 10 OFFSET ?""",
                        (campaign["id"], (page - 1) * 10)).fetchall()
    for r in rows:
        c1, c2, c3, info = st.columns([1, 1, 1, 3])
        triplet((c1, c2, c3), r)
        with info:
            st.markdown(candidate_caption(r))
            label_buttons(conn, r, "b")
        st.divider()

TIER_ORDER = ("confirmed", "likely", "weak", "not_recovered", "not_observable")
TIER_HELP = {"confirmed": "found, position agrees, the pipeline's own evidence of a real object, score >= 75",
             "likely": "found, position agrees, score >= 50", "weak": "found, but position or most checks disagree",
             "not_recovered": "frames processed, nothing at the published position",
             "not_observable": "no processed frame contains the published position (no frames / ZTF quality)"}
RESULT_MARK = {True: "pass", False: "FAIL", None: "n/a"}
REVAL_CUTOUT = 101


def check_value_text(v) -> str:
    """One text column: a check's value is a number, text, list, dict or None, and a mixed-type
    column cannot be sent to the browser as Arrow (Streamlit then 'auto-fixes' it with a warning)."""
    if v is None:
        return "—"
    return json.dumps(v) if isinstance(v, (dict, list)) else str(v)


def reval_frame_images(conn, f, ra, dec):
    """Science cutout centred on the published (or predicted) position, red circle = our detection;
    plus the difference cutout at our detection."""
    job, cand = data.frame_and_candidate(conn, f["job_id"], f.get("candidate_id"))
    sci = load_image(job["raw_fits_path"])
    px, py = (float(v) for v in WCS(load_header(job["raw_fits_path"])).wcs_world2pix(ra, dec, 1))
    gray = normalize_for_display(extract_cutout(sci, px, py, REVAL_CUTOUT))
    if cand is not None:
        lx, ly = cutout_local_position(px, py, REVAL_CUTOUT, cand["x_image"], cand["y_image"])
        img = mark_position(gray, lx, ly, radius=7)
        diff = normalize_for_display(extract_cutout(load_image(cand["diff_image_path"]), cand["x_image"], cand["y_image"], TRIPLET_SIZE))
    else:
        img = mark_position(gray, REVAL_CUTOUT // 2, REVAL_CUTOUT // 2, radius=7, color=(80, 160, 255))
        diff = None
    return job, cand, img, diff


with tab_reval:
    st.caption("40 published objects re-found from the public ZTF frames by this pipeline: 20 recent NEOs (MPC-accepted ZTF "
               "astrometry, JPL SBDB/Horizons) and 20 bright supernovae (ZTF Bright Transient Survey + TNS). The published "
               "record only says WHERE to look; every decision (filters, braai, linking, digest2, cross-match) is the pipeline's "
               "own. Score = % of applicable checks passed (no hidden weights). Not depending on the sidebar campaign.")
    res = data.revalidation_results(conn)
    if not res:
        st.info("No re-validation results yet - run scripts/seed_revalidation.py, the pipeline per campaign, then scripts/revalidate.py.")
    else:
        counts = {k: {t: 0 for t in TIER_ORDER} for k in ("neo", "sn")}
        for r in res:
            counts[r["kind"]][r["tier"]] += 1
        for k, title in (("neo", "NEOs"), ("sn", "Supernovae")):
            st.markdown(f"**{title}** ({sum(counts[k].values())})")
            for col, t in zip(st.columns(len(TIER_ORDER)), TIER_ORDER):
                col.metric(t.replace("_", " "), counts[k][t])
        st.caption(" · ".join(f"**{t}**: {h}" for t, h in TIER_HELP.items()))
        kinds = st.multiselect("Kind", ["neo", "sn"], default=["neo", "sn"], key="rv_kind")
        tiers = st.multiselect("Tier", list(TIER_ORDER), default=list(TIER_ORDER), key="rv_tier")
        shown = [r for r in res if r["kind"] in kinds and r["tier"] in tiers]

        def published_summary(r):
            p = r["published"]
            if r["kind"] == "neo":
                return f"{p.get('orbit_class')} · H {p.get('H')} · first obs {p.get('first_obs')} · {p.get('n_i41_obs')} ZTF obs / {p.get('n_i41_nights')} nights"
            return f"{p.get('type')} · z {p.get('redshift')} · BTS peak {p.get('bts_peak_mag')} ({p.get('bts_peak_utc', '')[:10]})"

        st.dataframe([{"kind": r["kind"], "rank": r["published"].get("rank"), "object": r["target"], "published": published_summary(r),
                       "tier": r["tier"], "score": r["score"],
                       "passed": " ".join(c["check"] for c in r["result"]["checks"] if c["passed"] is True),
                       "failed": " ".join(c["check"] for c in r["result"]["checks"] if c["passed"] is False)} for r in shown],
                     hide_index=True, width="stretch")
        if shown:
            pick = {f"{r['kind'].upper()} #{r['published'].get('rank')} {r['target']} · {r['tier']} · {r['score']}": r for r in shown}
            first = next((i for i, x in enumerate(shown) if x["result"].get("per_frame")), 0)   # open on one with frames
            r = pick[st.selectbox("Object", list(pick), index=first, key="rv_pick")]
            res_r, pub = r["result"], r["published"]
            left, right = st.columns([2, 3])
            with left:
                st.markdown(f"### {r['target']}\n**{r['tier']}** · score **{r['score']}** · campaign `{r['campaign_name']}`")
                st.markdown("**Published record**")
                st.json(pub, expanded=False)
                if r["kind"] == "sn" and pub.get("tns_url"):
                    st.markdown(f"[TNS page]({pub['tns_url']})")
                st.markdown(f"Frames: {res_r.get('frames')} · nights observable {res_r.get('nights_observable')} · recovered on "
                            f"{res_r.get('nights_recovered')}")
            with right:
                st.markdown("**Checks** (our measurement vs the rule)")
                st.dataframe([{"check": c["check"], "result": RESULT_MARK[c["passed"]], "value": check_value_text(c["value"]),
                               "rule": c["rule"]} for c in res_r["checks"]], hide_index=True, width="stretch")
            frames = res_r.get("per_frame") or []
            if frames:
                st.markdown("**Frames** - science image centred on the published position (NEO: MPC position moved to the frame's "
                            "mid-exposure). Red circle = our detection; blue = published position, nothing detected there. "
                            "Below: our difference-image cutout.")
                cols = st.columns(min(len(frames), 6))
                for i, f in enumerate(frames[:12]):
                    col = cols[i % len(cols)]
                    ra = f.get("pred_ra") if r["kind"] == "neo" else pub.get("ra_deg")
                    dec = f.get("pred_dec") if r["kind"] == "neo" else pub.get("dec_deg")
                    try:
                        job, cand, img, diff = reval_frame_images(conn, f, ra, dec)
                        sep = f.get("sep_arcsec")
                        col.image(img, caption=f"{capture_time(job['epoch_mid_mjd'])} {job['filtercode']}"
                                               + (f" · {sep:.2f}\"" if cand is not None and sep is not None else " · not detected"))
                        if diff is not None:
                            col.image(diff, caption=f"diff · mag {cand['mag_auto']:.2f} · braai {cand['rb_score'] if cand['rb_score'] is None else round(cand['rb_score'], 2)}")
                    except Exception as exc:
                        col.write(f"frame {f.get('job_id')}: {exc}")
