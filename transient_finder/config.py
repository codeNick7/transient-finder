import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "project_config.yaml"
# Lets tests (and ad-hoc runs) point every script at a throwaway config — temp DB, temp data
# root — without touching the real data/transient_finder.db (amendment A0.3).
CONFIG_ENV_VAR = "TRANSIENT_FINDER_CONFIG"
# Machine-specific values (e.g. the external raw-data volume) live in config/local.yaml, which is
# git-ignored and merged over the default config only - an explicit/env config is used as is.
LOCAL_OVERRIDE_PATH = REPO_ROOT / "config" / "local.yaml"


def _merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        base[k] = _merge(base.get(k) or {}, v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return base


def load_config(path: Path | None = None) -> dict:
    """Load the project config, resolving storage/database paths to absolute paths. Precedence:
    explicit `path` argument, then the TRANSIENT_FINDER_CONFIG env var, then
    config/project_config.yaml."""
    config_path = path or os.environ.get(CONFIG_ENV_VAR) or DEFAULT_CONFIG_PATH
    with open(config_path) as f:
        config = yaml.safe_load(f)
    if Path(config_path) == DEFAULT_CONFIG_PATH and LOCAL_OVERRIDE_PATH.exists():
        with open(LOCAL_OVERRIDE_PATH) as f:
            config = _merge(config, yaml.safe_load(f) or {})

    db_path = Path(config["database"]["path"])
    if not db_path.is_absolute():
        db_path = REPO_ROOT / db_path
    config["database"]["path"] = db_path

    raw_data_root = Path(config["storage"]["raw_data_root"])
    if not raw_data_root.is_absolute():
        raw_data_root = REPO_ROOT / raw_data_root
    config["storage"]["raw_data_root"] = raw_data_root

    return config
