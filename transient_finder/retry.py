import time
from typing import Callable, TypeVar

T = TypeVar("T")


def retry_with_backoff(
    fn: Callable[..., T],
    *args,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
    **kwargs,
) -> T:
    """Call fn(*args, **kwargs), retrying on `exceptions` with exponential backoff
    (base_delay, base_delay*2, base_delay*4, ...). Raises the last exception if every
    attempt fails. External APIs here (ALeRCE, IRSA) have no documented uptime guarantee
    and this pipeline runs unattended, so every external call goes through this."""
    last_exc: BaseException | None = None
    for attempt in range(max_attempts):
        try:
            return fn(*args, **kwargs)
        except exceptions as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                time.sleep(base_delay * (2**attempt))
    assert last_exc is not None
    raise last_exc
