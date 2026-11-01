"""config/local.yaml (git-ignored) is merged over the DEFAULT config only - an explicit or
TRANSIENT_FINDER_CONFIG config (tests, ad-hoc runs) is used exactly as given; nested keys merge,
and a relative raw_data_root resolves against the repository."""
import yaml

from transient_finder import config as C


def test_local_override_merges_over_the_default_only(tmp_path, monkeypatch):
    default = tmp_path / "project_config.yaml"
    default.write_text(yaml.safe_dump({"database": {"path": "data/x.db"}, "storage": {"raw_data_root": "raw", "keep_days": 30}}))
    local = tmp_path / "local.yaml"
    local.write_text(yaml.safe_dump({"storage": {"raw_data_root": "/Volumes/Big/raw"}}))
    monkeypatch.setattr(C, "DEFAULT_CONFIG_PATH", default)
    monkeypatch.setattr(C, "LOCAL_OVERRIDE_PATH", local)
    monkeypatch.delenv(C.CONFIG_ENV_VAR, raising=False)
    cfg = C.load_config()
    assert str(cfg["storage"]["raw_data_root"]) == "/Volumes/Big/raw" and cfg["storage"]["keep_days"] == 30

    other = tmp_path / "other.yaml"
    other.write_text(default.read_text())
    assert C.load_config(other)["storage"]["raw_data_root"] == C.REPO_ROOT / "raw"
    monkeypatch.setenv(C.CONFIG_ENV_VAR, str(other))
    assert C.load_config()["storage"]["raw_data_root"] == C.REPO_ROOT / "raw"
