import pytest

from transient_finder.storage import check_free_space


def test_passes_when_plenty_of_space(tmp_path):
    check_free_space(tmp_path, min_free_gb=0.001)  # essentially always true


def test_raises_when_below_configured_minimum(tmp_path):
    with pytest.raises(RuntimeError, match="below the configured minimum"):
        check_free_space(tmp_path, min_free_gb=1e9)  # 1 billion GB, never true
