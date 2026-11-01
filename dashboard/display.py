import numpy as np
from PIL import Image, ImageDraw

# Well above transient_finder.classification.cutouts.EDGE_PAD_VALUE (1e-9), well below any real
# sky background (typically tens-hundreds of ADU) — used to exclude edge-padding pixels from the
# percentile calculation. Real bug found live: a wide cutout extending past the real CCD frame
# edge is ~28% padding; including those near-zero pixels drags the 1st percentile down to ~0,
# stretching the REAL sky background (~150 ADU) up to ~227/255 - washing the whole image out to
# near-white instead of a normal dark background with bright stars.
PAD_EXCLUSION_THRESHOLD = 1.0


def normalize_for_display(arr: np.ndarray) -> np.ndarray:
    """Sigma-clipped stretch to uint8 for st.image — display-only, not pipeline logic. Real
    finding (user-reported, confirmed by inspecting the actual rendered image, not just a
    summary statistic): a plain 1st-99th-percentile linear stretch puts the background median
    near the MIDDLE of the output range by construction (background pixels dominate the
    percentile computation), giving a washed-out mid-gray field instead of the standard
    astronomical convention of a dark background with bright point sources standing out.
    Fixed by anchoring the stretch to (median - 0.5*std, median + 5*std) of the real
    (non-padding) pixels — background clips near black, only genuinely bright sources (stars,
    several sigma above background) reach toward white. Verified against real data: background
    renders at ~23/255 (dark gray) instead of ~97-227/255 (washed out)."""
    try:
        real_pixels = arr[arr > PAD_EXCLUSION_THRESHOLD]
        sample = real_pixels if real_pixels.size > 0 else arr
        median = np.nanmedian(sample)
        std = np.nanstd(sample)
        if not np.isfinite(median):
            median = 0.0
        if not np.isfinite(std) or std <= 0:
            std = 1.0
        lo = median - 0.5 * std
        hi = median + 5 * std
        if hi <= lo:
            hi = lo + 1.0
        clipped = np.clip(np.nan_to_num(arr), lo, hi)
        return ((clipped - lo) / (hi - lo) * 255).astype(np.uint8)
    except Exception:
        return np.full_like(arr, 128, dtype=np.uint8)


def cutout_local_position(center_x: float, center_y: float, size: int, point_x: float, point_y: float) -> tuple[float, float]:
    """Where does FITS 1-indexed (point_x, point_y) land within a `size`x`size` cutout that was
    extracted centered on FITS 1-indexed (center_x, center_y)? Mirrors
    transient_finder.classification.cutouts.extract_cutout's exact rounding convention — used to
    mark a candidate's real detected position within a wide cutout centered on a DIFFERENT
    (fixed sky reference) point, not necessarily the candidate's own position."""
    half = size // 2
    cy = int(round(center_y)) - 1
    cx = int(round(center_x)) - 1
    row_start = cy - half
    col_start = cx - half
    local_x = (point_x - 1) - col_start
    local_y = (point_y - 1) - row_start
    return local_x, local_y


def mark_position(gray: np.ndarray, x: float, y: float, radius: int = 8, color: tuple = (255, 0, 0)) -> Image.Image:
    """Overlay a circle marker at LOCAL pixel (x, y) within a normalized uint8 grayscale array,
    returning an RGB PIL Image — display-only annotation, not pipeline logic. (x, y) must already
    be in this cutout's own 0-indexed local coordinate system, not the full-frame FITS one — the
    caller is responsible for that conversion (see dashboard/app.py's Tracklet Progression tab)."""
    rgb = np.stack([gray, gray, gray], axis=-1)
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.ellipse([x - radius, y - radius, x + radius, y + radius], outline=color, width=2)
    return img


def draw_line(img: Image.Image, x0: float, y0: float, x1: float, y1: float, color: tuple = (255, 64, 64), width: int = 2) -> Image.Image:
    """Overlay a line (local pixel coordinates, 0-indexed) - a fitted trail or a streak."""
    draw = ImageDraw.Draw(img)
    draw.line([(x0, y0), (x1, y1)], fill=color, width=width)
    return img


def fill_masked(cutout: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Section S4 display rule: in non-satellite views, pixels on a satellite streak are replaced by
    the local background (median of the cutout's unmasked pixels), so a streak does not dominate
    the stretch or look like a source. The satellite view shows the original image."""
    if mask is None or not mask.any():
        return cutout
    out = cutout.astype(np.float32).copy()
    background = np.nanmedian(out[~mask]) if (~mask).any() else 0.0
    out[mask] = background
    return out


def blink_gif(frames: list[np.ndarray], duration_ms: int = 600) -> bytes:
    """Animated GIF of equally sized uint8 (or RGB) frames - the classic blink comparison."""
    import io
    images = [Image.fromarray(f) if isinstance(f, np.ndarray) else f for f in frames]
    buf = io.BytesIO()
    images[0].save(buf, format="GIF", save_all=True, append_images=images[1:], duration=duration_ms, loop=0)
    return buf.getvalue()
