import pytest

from transient_finder.retry import retry_with_backoff


def test_succeeds_on_first_try():
    calls = []

    def fn():
        calls.append(1)
        return "ok"

    assert retry_with_backoff(fn, max_attempts=3, base_delay=0) == "ok"
    assert len(calls) == 1


def test_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    calls = []

    def fn():
        calls.append(1)
        if len(calls) < 3:
            raise ValueError("transient failure")
        return "ok"

    assert retry_with_backoff(fn, max_attempts=3, base_delay=0, exceptions=(ValueError,)) == "ok"
    assert len(calls) == 3


def test_raises_after_exhausting_attempts(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)

    def fn():
        raise ValueError("always fails")

    with pytest.raises(ValueError):
        retry_with_backoff(fn, max_attempts=3, base_delay=0, exceptions=(ValueError,))


def test_does_not_catch_unlisted_exceptions():
    def fn():
        raise KeyError("not retried")

    with pytest.raises(KeyError):
        retry_with_backoff(fn, max_attempts=3, base_delay=0, exceptions=(ValueError,))
