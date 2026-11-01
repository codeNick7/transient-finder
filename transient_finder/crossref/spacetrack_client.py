"""Space-Track.org client for HISTORICAL element sets (amendment S1, user decision D2).

Space-Track's published API rules (www.space-track.org/documentation, read 2026-10-31):
- fewer than 30 requests per minute and 300 per hour (exceeding them can suspend the account);
- gp_history is "1 / lifetime": download each record once, store it, never download it again;
- each user needs their own account; credentials are never shared.
So: one gp_history query per campaign window, cached on disk permanently (a second download of the
same window is refused), a stricter self-imposed rate limit, credentials from a local untracked
file or the environment - never logged, never in code.
"""
import os
import time
from pathlib import Path

import requests

BASE = "https://www.space-track.org"
LOGIN = BASE + "/ajaxauth/login"
LOGOUT = BASE + "/ajaxauth/logout"
MAX_PER_MINUTE = 20      # Space-Track allows < 30
MAX_PER_HOUR = 200       # Space-Track allows < 300
USER_KEY, PASS_KEY = "SPACETRACKUSER", "SPACETRACKPASS"


class CredentialsMissing(Exception):
    pass


class AlreadyDownloaded(Exception):
    """gp_history data is '1 / lifetime': a cached window is never downloaded again."""


def read_credentials(env_file: Path | None) -> tuple[str, str]:
    """From the environment, else KEY=VALUE lines of a local untracked file. Values are never
    printed or logged; errors name only the missing KEYS."""
    values = {}
    if env_file is not None and Path(env_file).exists():
        for line in Path(env_file).read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                values[k.strip()] = v.strip().strip('"').strip("'")
    user = os.environ.get(USER_KEY) or values.get(USER_KEY)
    password = os.environ.get(PASS_KEY) or values.get(PASS_KEY)
    missing = [k for k, v in ((USER_KEY, user), (PASS_KEY, password)) if not v]
    if missing:
        raise CredentialsMissing(f"Space-Track credential key(s) not set: {missing}")
    return user, password


class RateLimiter:
    def __init__(self, per_minute: int = MAX_PER_MINUTE, per_hour: int = MAX_PER_HOUR, clock=time.monotonic, sleep=time.sleep):
        self.per_minute, self.per_hour, self.clock, self.sleep = per_minute, per_hour, clock, sleep
        self.calls: list[float] = []

    def wait(self) -> None:
        now = self.clock()
        self.calls = [t for t in self.calls if now - t < 3600]
        if len(self.calls) >= self.per_hour:
            raise RuntimeError(f"self-imposed Space-Track limit of {self.per_hour} requests/hour reached")
        recent = [t for t in self.calls if now - t < 60]
        if len(recent) >= self.per_minute:
            self.sleep(60 - (now - recent[0]) + 0.5)
        self.calls.append(self.clock())


class SpaceTrackClient:
    def __init__(self, user: str, password: str, session=None, limiter: RateLimiter | None = None):
        self._user, self._password = user, password
        self.session = session or requests.Session()
        self.limiter = limiter or RateLimiter()
        self.logged_in = False

    def __repr__(self):  # never show credentials
        return "SpaceTrackClient(<credentials hidden>)"

    def login(self) -> None:
        self.limiter.wait()
        r = self.session.post(LOGIN, data={"identity": self._user, "password": self._password}, timeout=60)
        if r.status_code != 200 or "Failed" in r.text:
            raise RuntimeError(f"Space-Track login failed (HTTP {r.status_code})")
        self.logged_in = True

    def query(self, path: str, timeout: float = 600) -> str:
        if not self.logged_in:
            self.login()
        self.limiter.wait()
        r = self.session.get(BASE + path, timeout=timeout)
        r.raise_for_status()
        return r.text

    def logout(self) -> None:
        if self.logged_in:
            self.limiter.wait()
            self.session.get(LOGOUT, timeout=60)
            self.logged_in = False


# Observed 2026-10-31: two different gp_history windows each returned EXACTLY 500,000 element sets,
# ending mid-catalogue (NORAD 42140 of ~47k in 2021; 45151 of ~62k in Dec 2024) - a server-side row
# cap. A page of this size means "more remains": the download continues by NORAD id.
API_ROW_LIMIT = 500_000


def history_path(epoch_start: str, epoch_end: str, norad: str | None = None) -> str:
    """gp_history element sets whose EPOCH lies in [start, end] (YYYY-MM-DD), 3-line format,
    optionally restricted by a NORAD predicate (e.g. '42140' or '>42140')."""
    sel = f"/NORAD_CAT_ID/{norad}" if norad else ""
    return (f"/basicspacedata/query/class/gp_history{sel}/EPOCH/{epoch_start}--{epoch_end}"
            f"/orderby/NORAD_CAT_ID,EPOCH/format/3le")


def split_records(text: str) -> list[tuple[str, str, str]]:
    lines = [l.rstrip() for l in text.splitlines() if l.strip()]
    return [tuple(lines[k:k + 3]) for k in range(0, len(lines) - 2, 3)
            if lines[k].startswith("0 ") and lines[k + 1].startswith("1 ") and lines[k + 2].startswith("2 ")]


ALPHA5 = {c: 10 + i for i, c in enumerate("ABCDEFGHJKLMNPQRSTUVWXYZ")}  # I and O are not used


def norad_of(record: tuple[str, str, str]) -> int:
    """Catalog number from line 1, including Alpha-5 (ids >= 100000: a leading letter A-Z without
    I/O = 10-33, e.g. 'T0000' = 270000; real records in our 2024 download)."""
    field = record[1][2:7]
    if field[0].isalpha():
        return ALPHA5[field[0].upper()] * 10000 + int(field[1:])
    return int(field)


def complete_marker(cache_file: Path) -> Path:
    return Path(str(cache_file) + ".complete")


def complete_history(client: "SpaceTrackClient", epoch_start: str, epoch_end: str, cache_file: Path) -> dict:
    """Download (or finish downloading) a window's history into cache_file, page by page in NORAD
    order, without re-downloading what is already there - except the one object a truncated page
    ended inside, whose history is re-fetched whole (tens of records). Writes a .complete marker;
    a completed window is never downloaded again."""
    cache_file = Path(cache_file)
    marker = complete_marker(cache_file)
    if marker.exists():
        raise AlreadyDownloaded(f"{cache_file} is complete - gp_history is downloaded once (Space-Track rule)")
    records = split_records(cache_file.read_text()) if cache_file.exists() else []
    pages = []
    if not records:
        first = split_records(client.query(history_path(epoch_start, epoch_end)))
        pages.append(len(first))
        records = first
        truncated = len(first) >= API_ROW_LIMIT
    else:
        truncated = len(records) >= API_ROW_LIMIT
    while truncated:
        last = norad_of(records[-1])
        records = [r for r in records if norad_of(r) != last]        # boundary object: re-fetch it whole
        boundary = split_records(client.query(history_path(epoch_start, epoch_end, str(last))))
        rest = split_records(client.query(history_path(epoch_start, epoch_end, f">{last}")))
        pages += [len(boundary), len(rest)]
        records += boundary + rest
        truncated = len(rest) >= API_ROW_LIMIT
    if not records:
        raise RuntimeError("Space-Track returned no element sets for the window")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(cache_file.suffix + ".part")
    tmp.write_text("\n".join("\n".join(r) for r in records) + "\n")
    tmp.rename(cache_file)
    marker.write_text(f"{len(records)} element sets, pages {pages}\n")
    return {"records": len(records), "objects": len({norad_of(r) for r in records}), "pages": pages}


def fetch_history_once(client: "SpaceTrackClient", epoch_start: str, epoch_end: str, cache_file: Path) -> Path:
    """Backward-compatible entry point: a full (paginated) download of a window not yet cached."""
    if Path(cache_file).exists():
        raise AlreadyDownloaded(f"{cache_file} exists - gp_history is downloaded once per window (Space-Track rule)")
    complete_history(client, epoch_start, epoch_end, cache_file)
    return Path(cache_file)
