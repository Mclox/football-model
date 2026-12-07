"""Shared configuration and helpers for the football-model pipeline."""
from __future__ import annotations

import datetime as dt
import difflib
import json
import logging
import os
import re
import time
import unicodedata
from pathlib import Path
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
DATA.mkdir(exist_ok=True)
RAW.mkdir(exist_ok=True)


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Load key=value pairs from .env into os.environ without overwriting existing env vars."""
    if not path.exists():
        return
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                os.environ.setdefault(k, v)
    except OSError:
        pass


_load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


log = get_logger("common")

# code: (name, country, tier, understat, api-football id, odds-api key, (europe spots, relegation spots))
LEAGUES = {
    "E0": ("Premier League", "ENG", 1, "EPL", 39, "soccer_epl", (5, 3)),
    "E1": ("Championship", "ENG", 2, None, 40, "soccer_efl_champ", (6, 3)),
    "E2": ("League One", "ENG", 3, None, 41, "soccer_england_league1", (6, 4)),
    "E3": ("League Two", "ENG", 4, None, 42, "soccer_england_league2", (7, 2)),
    "EC": ("National League", "ENG", 5, None, 43, None, (7, 4)),
    "SC0": ("Scottish Premiership", "SCO", 1, None, 179, "soccer_spl", (4, 1)),
    "SC1": ("Scottish Championship", "SCO", 2, None, 180, None, (4, 1)),
    "SC2": ("Scottish League One", "SCO", 3, None, 183, None, (4, 1)),
    "SC3": ("Scottish League Two", "SCO", 4, None, 184, None, (4, 1)),
    "D1": ("Bundesliga", "GER", 1, "Bundesliga", 78, "soccer_germany_bundesliga", (6, 3)),
    "D2": ("2. Bundesliga", "GER", 2, None, 79, "soccer_germany_bundesliga2", (3, 3)),
    "I1": ("Serie A", "ITA", 1, "Serie_A", 135, "soccer_italy_serie_a", (6, 3)),
    "I2": ("Serie B", "ITA", 2, None, 136, "soccer_italy_serie_b", (8, 4)),
    "SP1": ("La Liga", "ESP", 1, "La_liga", 140, "soccer_spain_la_liga", (6, 3)),
    "SP2": ("Segunda Division", "ESP", 2, None, 141, "soccer_spain_segunda_division", (6, 4)),
    "F1": ("Ligue 1", "FRA", 1, "Ligue_1", 61, "soccer_france_ligue_one", (5, 3)),
    "F2": ("Ligue 2", "FRA", 2, None, 62, "soccer_france_ligue_two", (5, 3)),
    "N1": ("Eredivisie", "NED", 1, None, 88, "soccer_netherlands_eredivisie", (5, 3)),
    "B1": ("Belgian Pro League", "BEL", 1, None, 144, "soccer_belgium_first_div", (4, 2)),
    "P1": ("Primeira Liga", "POR", 1, None, 94, "soccer_portugal_primeira_liga", (5, 3)),
    "T1": ("Super Lig", "TUR", 1, None, 203, "soccer_turkey_super_league", (4, 4)),
    "G1": ("Super League Greece", "GRE", 1, None, 197, "soccer_greece_super_league", (4, 2)),
}

# Starting Elo per tier for the built-in Elo (used when a team first appears).
TIER_ELO = {1: 1600, 2: 1450, 3: 1350, 4: 1260, 5: 1180}

# Default model parameters (overwritten by data/params.json produced by backtest.py).
DEFAULT_PARAMS = {
    "half_life_days": 180.0,   # time-decay of match weights
    "xg_weight": 0.6,          # share of xG (or shots-on-target proxy) vs actual goals
    "elo_weight": 0.3,         # blend of Elo-implied goals with rating-implied goals (log space)
    "prior_matches": 6.0,      # shrinkage toward league average, in pseudo-matches
    "sharpness": 1.0,          # >1 stretches the home/away goal ratio (calibration)
    "rho": -0.08,              # Dixon-Coles low-score correlation
    "min_ev": 0.03,            # minimum EV for a bet to be recommended
    "market_weight": 0.5,      # blend of model and no-vig market probability used for EV
    "min_odds": 1.3,
    "max_odds": 6.0,
    # markets a bet may be recommended in (European bookmakers: no Asian handicap)
    "bet_markets": ["1X2", "O/U", "BTTS"],
}


def load_params() -> dict:
    p = dict(DEFAULT_PARAMS)
    f = DATA / "params.json"
    if f.exists():
        try:
            p.update(json.loads(f.read_text()).get("params", {}))
        except Exception as e:  # noqa: BLE001
            log.warning("could not read params.json: %s", e)
    return p


def season_code(date: dt.date | None = None, offset: int = 0) -> str:
    """football-data season code, e.g. '2627'. offset=-1 gives the previous season."""
    d = date or dt.date.today()
    start = d.year if d.month >= 7 else d.year - 1
    start += offset
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def season_start_year(code: str) -> int:
    return 2000 + int(code[:2])


_session = requests.Session()
_session.headers["User-Agent"] = "football-model/1.0 (+https://github.com)"

DEFAULT_HTTP_TIMEOUT = 10.0
DEFAULT_HTTP_RETRIES = 2
DEFAULT_HTTP_BACKOFF = 1.0
DEFAULT_HTTP_FAIL_THRESHOLD = 2

_host_failures: dict[str, int] = {}
_host_down: set[str] = set()


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


def reset_http_state() -> None:
    """Clear per-host failure tracking (useful in tests or long-lived processes)."""
    _host_failures.clear()
    _host_down.clear()


def http_get(url: str, *, params=None, headers=None, timeout=None, retries=None, backoff=None):
    """GET with retries and per-host fast-fail. Returns a Response or None; never raises.

    Defaults can be overridden via environment variables:
      HTTP_TIMEOUT (default 10s), HTTP_RETRIES (default 2),
      HTTP_BACKOFF (default 1s), HTTP_FAIL_THRESHOLD (default 2; 0 disables fast-fail).
    """
    host = urlparse(url).netloc
    fail_threshold = _env_int("HTTP_FAIL_THRESHOLD", DEFAULT_HTTP_FAIL_THRESHOLD)
    if host and fail_threshold > 0 and host in _host_down:
        return None
    eff_timeout = _env_float("HTTP_TIMEOUT", DEFAULT_HTTP_TIMEOUT) if timeout is None else timeout
    eff_retries = max(1, _env_int("HTTP_RETRIES", DEFAULT_HTTP_RETRIES) if retries is None else retries)
    eff_backoff = _env_float("HTTP_BACKOFF", DEFAULT_HTTP_BACKOFF) if backoff is None else backoff
    net_err = False
    for attempt in range(eff_retries):
        try:
            r = _session.get(url, params=params, headers=headers, timeout=eff_timeout)
            if host:
                _host_failures[host] = 0
            if r.status_code == 200:
                return r
            if r.status_code in (401, 403, 404, 429):
                log.warning("GET %s -> %s", url, r.status_code)
                return r if r.status_code == 429 else None
            log.warning("GET %s -> %s (attempt %d/%d)", url, r.status_code, attempt + 1, eff_retries)
            net_err = False
        except requests.RequestException as e:
            net_err = True
            log.warning("GET %s failed: %s (attempt %d/%d)", url, e, attempt + 1, eff_retries)
        if attempt + 1 < eff_retries:
            time.sleep(eff_backoff * (attempt + 1))
    if net_err and host and fail_threshold > 0:
        _host_failures[host] = _host_failures.get(host, 0) + 1
        if _host_failures[host] >= fail_threshold:
            _host_down.add(host)
            log.warning("Host %s unreachable after %d consecutive failures; skipping further requests this run",
                        host, _host_failures[host])
    return None


# ---------------------------------------------------------------- name matching
_STOP = {"fc", "cf", "afc", "sc", "ac", "as", "ssc", "sv", "fk", "sk", "cd", "ud", "rc", "rcd", "sd",
         "club", "de", "calcio", "1", "vfb", "vfl", "tsg", "bsc", "fsv", "the", "and", "ca", "olympique", "stade"}

ALIASES = {
    "man united": "manchester united", "man utd": "manchester united", "man city": "manchester city",
    "nott'm forest": "nottingham forest", "forest": "nottingham forest", "wolves": "wolverhampton",
    "spurs": "tottenham", "sheffield weds": "sheffield wednesday", "sheffield utd": "sheffield united",
    "qpr": "queens park rangers", "peterboro": "peterborough united", "bristol rvs": "bristol rovers",
    "celta fortuna": "celta b", "celta vigo b": "celta b",
    "inter milan": "internazionale", "internazionale milano": "internazionale", "stade lavallois": "laval",
    "sporting lisbon": "sporting cp", "vitoria sc": "guimaraes", "vitoria guimaraes": "guimaraes",
    "amed sk": "amedspor", "basaksehir": "buyuksehyr", "istanbul basaksehir": "buyuksehyr",
    "erzurum bb": "erzurumspor", "olympiakos piraeus": "olympiacos", "west brom": "west bromwich", "mk dons": "milton keynes dons",
    "rb leipzig": "rasenballsport leipzig", "leipzig": "rasenballsport leipzig",
    "fc koln": "fc cologne", "koln": "fc cologne", "cologne": "fc cologne", "ath bilbao": "athletic club bilbao",
    "atl madrid": "atletico madrid",
    "sociedad": "real sociedad", "betis": "real betis", "espanol": "espanyol", "vallecano": "rayo vallecano",
    "celta": "celta vigo", "la coruna": "deportivo la coruna", "sp gijon": "sporting gijon",
    "m'gladbach": "borussia monchengladbach", "gladbach": "borussia monchengladbach",
    "dortmund": "borussia dortmund", "ein frankfurt": "eintracht frankfurt",
    "leverkusen": "bayer leverkusen", "bayern munich": "bayern", "hertha": "hertha berlin",
    "inter": "internazionale", "milan": "ac milan", "paris sg": "paris saint germain", "psg": "paris saint germain",
    "st etienne": "saint etienne", "sp lisbon": "sporting cp", "sporting": "sporting cp",
    "psv eindhoven": "psv", "for sittard": "fortuna sittard", "nijmegen": "nec", "st truiden": "sint truiden",
    "club brugge": "brugge", "st gilloise": "union saint gilloise", "olympiakos": "olympiacos",
}


def norm_name(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower().strip()
    s = s.replace("&", "and").replace(".", "").replace("-", " ")
    s = re.sub(r"\s+", " ", s)
    s = ALIASES.get(s, s)
    toks = [t for t in re.split(r"[^a-z0-9']+", s) if t and t not in _STOP]
    out = " ".join(toks) or s
    if out in ALIASES and ALIASES[out] != s:  # e.g. "1. FC Koln" -> "koln" -> "fc cologne"
        return norm_name(ALIASES[out])
    return out


def match_name(name: str, candidates, cutoff: float = 0.72) -> str | None:
    """Fuzzy-match `name` against candidates (same country/league). Returns best candidate or None."""
    cands = list(candidates)
    if not cands:
        return None
    if name in cands:
        return name
    target = norm_name(name)
    normed = {c: norm_name(c) for c in cands}
    for c, n in normed.items():
        if n == target:
            return c
    best, best_score = None, 0.0
    for c, n in normed.items():
        score = difflib.SequenceMatcher(None, target, n).ratio()
        # token containment bonus (e.g. "bayern" vs "bayern munchen")
        tt, nt = set(target.split()), set(n.split())
        if tt and nt and (tt <= nt or nt <= tt):
            score = max(score, 0.85 + 0.1 * score)  # containment; ties broken by string similarity
        if score > best_score:
            best, best_score = c, score
    return best if best_score >= cutoff else None


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=str, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default
