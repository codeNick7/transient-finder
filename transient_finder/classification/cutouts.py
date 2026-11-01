import numpy as np

EDGE_PAD_VALUE = 1e-9  # Duev et al. 2019 §Data: "padded using a constant pixel value of 10^-9"


def extract_cutout(data: np.ndarray, x: float, y: float, size: int = 63) -> np.ndarray:
    """Centered size x size crop at FITS 1-indexed (x, y) [SExtractor X_IMAGE/Y_IMAGE
    convention]. Parts extending past the array edge are padded with EDGE_PAD_VALUE, not zero —
    the exact convention confirmed from the braai paper (not assumed)."""
    half = size // 2
    cy = int(round(y)) - 1
    cx = int(round(x)) - 1
    row_start, row_end = cy - half, cy + half + 1
    col_start, col_end = cx - half, cx + half + 1

    cutout = np.full((size, size), EDGE_PAD_VALUE, dtype=np.float32)

    src_row_start = max(row_start, 0)
    src_row_end = min(row_end, data.shape[0])
    src_col_start = max(col_start, 0)
    src_col_end = min(col_end, data.shape[1])

    if src_row_start >= src_row_end or src_col_start >= src_col_end:
        return cutout

    dst_row_start = src_row_start - row_start
    dst_row_end = dst_row_start + (src_row_end - src_row_start)
    dst_col_start = src_col_start - col_start
    dst_col_end = dst_col_start + (src_col_end - src_col_start)

    cutout[dst_row_start:dst_row_end, dst_col_start:dst_col_end] = data[
        src_row_start:src_row_end, src_col_start:src_col_end
    ]
    return cutout


def l2_normalize(cutout: np.ndarray) -> np.ndarray:
    """Independent L2-normalization of a single channel, per the braai paper — NOT a joint
    normalization across channels."""
    norm = np.sqrt(np.sum(cutout.astype(np.float64) ** 2))
    if norm == 0:
        return cutout.astype(np.float32)
    return (cutout / norm).astype(np.float32)


def build_triplet(
    science_data: np.ndarray,
    template_data: np.ndarray,
    diff_data: np.ndarray,
    x: float,
    y: float,
    size: int = 63,
) -> np.ndarray:
    """Build the (size, size, 3) input triplet in (science, template, diff) channel order —
    confirmed from the braai paper's own wording, each channel independently L2-normalized."""
    science = l2_normalize(extract_cutout(science_data, x, y, size))
    template = l2_normalize(extract_cutout(template_data, x, y, size))
    diff = l2_normalize(extract_cutout(diff_data, x, y, size))
    return np.stack([science, template, diff], axis=-1)
