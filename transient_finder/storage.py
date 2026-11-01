import shutil
from pathlib import Path


def check_free_space(path: Path, min_free_gb: float) -> None:
    """Pre-flight guard (docs/plan Phase 7) — refuse to proceed with a download/write once free
    space on `path`'s filesystem drops below min_free_gb, mirroring the find-asteroids memory
    pre-flight gate's "refuse before the risky action" structure, rather than silently filling
    the drive."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(path).free / 1024**3
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"only {free_gb:.1f} GB free at {path} — below the configured minimum "
            f"{min_free_gb} GB (config.storage.min_free_space_gb); refusing to proceed"
        )
