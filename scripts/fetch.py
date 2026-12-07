"""Stage 0: download fixtures, match history, xG and Elo into data/.

Every source is optional: a failed download is logged and the pipeline continues
with whatever data is available.
"""
from __future__ import annotations

import datetime as dt
import io
import json

import numpy as np
import pandas as pd

from common import DATA, LEAGUES, RAW, get_logger, http_get, match_name, read_json, season_code, season_start_year

log = get_logger("fetch")

FD_BASE = "https://www.football-data.co.uk"
KEEP = ["Div", "Date", "Time", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HTHG", "HTAG", "Referee",
        "HS", "AS", "HST", "AST", "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR", "HxG", "AxG",
        "AvgH", "AvgD", "AvgA", "MaxH", "MaxD", "MaxA", "B365H", "B365D", "B365A", "PSH", "PSD", "PSA",
        "Avg>2.5", "Avg<2.5", "Max>2.5", "Max<2.5", "AHh", "AvgAHH", "AvgAHA", "MaxAHH", "MaxAHA",
        "AvgCH", "AvgCD", "AvgCA", "MaxCH", "MaxCD", "MaxCA", "PSCH", "PSCD", "PSCA",
        "AvgC>2.5", "AvgC<2.5", "AHCh", "AvgCAHH", "AvgCAHA"]
BOOK_PREFIXES = ["B365", "BFD", "BV", "BW", "PP", "SKB", "PS", "WH", "IW", "VC", "LB", "CL", "BMGM"]


def _read_csv_bytes(content: bytes) -> pd.DataFrame | None:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(content), encoding=enc, on_bad_lines="skip", low_memory=False)
            df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
            return df.dropna(how="all")
        except Exception:  # noqa: BLE001
            continue
    return None


def parse_dates(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    d2 = pd.to_datetime(s, format="%d/%m/%y", errors="coerce")
    d3 = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    return d.fillna(d2).fillna(d3)


def _normalize_history(h: pd.DataFrame) -> pd.DataFrame:
    if h is None or h.empty:
        return pd.DataFrame()
    h = h.copy()
    if not pd.api.types.is_datetime64_any_dtype(h["Date"]):
        h["Date"] = parse_dates(h["Date"].astype(str))
    h = h.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    for c in h.columns:
        if c not in ("Div", "Date", "Time", "HomeTeam", "AwayTeam", "Season", "Referee", "xGSource"):
            h[c] = pd.to_numeric(h[c], errors="coerce")
    if "Season" not in h.columns:
        h["Season"] = [season_code(d.date()) for d in h["Date"]]
    h["Season"] = h["Season"].astype(str).str.zfill(4)
    return h.sort_values("Date").reset_index(drop=True)


def load_history_from_raw(seasons: list[str] | None = None) -> pd.DataFrame:
    """Rebuild match history from cached CSVs in data/raw/."""
    frames = []
    if seasons:
        paths = [RAW / f"{s}_{lg}.csv" for s in seasons for lg in LEAGUES]
    else:
        paths = sorted(RAW.glob("*_*.csv"))
    for p in paths:
        if not p.exists():
            continue
        try:
            df = pd.read_csv(p, low_memory=False)
            if len(df) and "HomeTeam" in df.columns:
                frames.append(df)
        except Exception as e:  # noqa: BLE001
            log.warning("could not read cached %s: %s", p.name, e)
    return _normalize_history(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame()


def load_history_from_track_record() -> pd.DataFrame:
    """Reconstruct a fallback history DataFrame from settled games in data/track_record.json."""
    ledger = read_json(DATA / "track_record.json")
    if not ledger or not ledger.get("games"):
        return pd.DataFrame()
    rows = []
    for g in ledger["games"].values():
        res = g.get("result")
        if not res or res.get("hg") is None or res.get("ag") is None:
            continue
        if g.get("league") not in LEAGUES:
            continue
        d_str = res.get("played") or g.get("date")
        try:
            d = dt.date.fromisoformat(str(d_str)[:10])
        except ValueError:
            continue
        rows.append({
            "Div": g["league"], "Date": pd.Timestamp(d), "Time": g.get("time"),
            "HomeTeam": g["home"], "AwayTeam": g["away"],
            "FTHG": int(res["hg"]), "FTAG": int(res["ag"]),
            "Season": season_code(d),
        })
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for col in ("HTHG", "HTAG", "HS", "AS", "HST", "AST", "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR", "HxG", "AxG"):
        df[col] = np.nan
    df["Referee"] = None
    return _normalize_history(df)


def load_cached_history(seasons: list[str] | None = None) -> pd.DataFrame:
    """Load match history from local caches: history.csv -> data/raw/*.csv -> track_record.json."""
    hist_path = DATA / "history.csv"
    if hist_path.exists():
        try:
            df = pd.read_csv(hist_path, parse_dates=["Date"], low_memory=False)
            df = _normalize_history(df)
            if len(df):
                return df
        except Exception as e:  # noqa: BLE001
            log.warning("could not read %s: %s", hist_path.name, e)
    raw_df = load_history_from_raw(seasons)
    if len(raw_df):
        log.info("history: loaded %d cached matches from data/raw/", len(raw_df))
        return raw_df
    tr_df = load_history_from_track_record()
    if len(tr_df):
        log.warning("history: using %d settled matches from data/track_record.json as offline fallback", len(tr_df))
        return tr_df
    return pd.DataFrame()


def load_fixtures_from_predictions(today: dt.date | None = None) -> pd.DataFrame:
    """Reconstruct upcoming fixtures (with cached odds) from data/predictions.json."""
    pred = read_json(DATA / "predictions.json")
    if not pred or not pred.get("games"):
        return pd.DataFrame()
    rows = []
    for g in pred["games"]:
        if g.get("league") not in LEAGUES:
            continue
        row = {
            "Div": g["league"], "Date": pd.Timestamp(g["date"]), "Time": g.get("time"),
            "HomeTeam": g["home"], "AwayTeam": g["away"], "BookSpread": g.get("book_spread", np.nan),
        }
        for ev in g.get("evals") or []:
            mk, sel = ev.get("market"), ev.get("selection")
            avg, mx = ev.get("avg_odds"), ev.get("odds")
            if mk == "1X2" and sel in ("H", "D", "A"):
                if avg:
                    row[f"Avg{sel}"] = float(avg)
                if mx:
                    row[f"Max{sel}"] = float(mx)
            elif mk == "O/U 2.5" and sel in ("Over", "Under"):
                sym = ">2.5" if sel == "Over" else "<2.5"
                if avg:
                    row[f"Avg{sym}"] = float(avg)
                if mx:
                    row[f"Max{sym}"] = float(mx)
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if today is not None:
        upcoming = df[df["Date"] >= pd.Timestamp(today)]
        if len(upcoming):
            df = upcoming
    return df.reset_index(drop=True)


def load_cached_fixtures(today: dt.date | None = None) -> pd.DataFrame:
    """Load fixtures from local caches: data/fixtures.csv -> data/predictions.json."""
    fx_path = DATA / "fixtures.csv"
    if fx_path.exists():
        try:
            df = pd.read_csv(fx_path, parse_dates=["Date"])
            if len(df):
                return df
        except Exception as e:  # noqa: BLE001
            log.warning("could not read %s: %s", fx_path.name, e)
    pred_df = load_fixtures_from_predictions(today)
    if len(pred_df):
        log.warning("fixtures: reusing %d cached games from data/predictions.json", len(pred_df))
        return pred_df
    return pd.DataFrame()


def bookmaker_spread(df: pd.DataFrame) -> pd.Series:
    """Std-dev of implied home-win probability across individual bookmakers (disagreement)."""
    cols = [f"{p}H" for p in BOOK_PREFIXES if f"{p}H" in df.columns]
    if not cols:
        return pd.Series(np.nan, index=df.index)
    imp = 1.0 / df[cols].apply(pd.to_numeric, errors="coerce")
    return imp.std(axis=1)


# ---------------------------------------------------------------- fixtures
def fetch_fixtures(days: int = 7, today: dt.date | None = None) -> pd.DataFrame:
    today = today or dt.date.today()
    r = http_get(f"{FD_BASE}/fixtures.csv")
    if r is None:
        log.error("fixtures.csv unavailable; trying local cache")
        return load_cached_fixtures(today)
    df = _read_csv_bytes(r.content)
    if df is None or df.empty:
        return load_cached_fixtures(today)
    df = df[df["Div"].isin(LEAGUES)].copy()
    df["Date"] = parse_dates(df["Date"])
    start, end = pd.Timestamp(today), pd.Timestamp(today + dt.timedelta(days=days))
    df = df[(df["Date"] >= start) & (df["Date"] <= end)]
    df["BookSpread"] = bookmaker_spread(df)
    keep = [c for c in KEEP if c in df.columns] + ["BookSpread"]
    df = df[keep].reset_index(drop=True)
    df.to_csv(DATA / "fixtures.csv", index=False)
    log.info("fixtures: %d games in %d leagues", len(df), df["Div"].nunique() if len(df) else 0)
    return df


# ---------------------------------------------------------------- history
def fetch_league_season(league: str, season: str, force: bool = False) -> pd.DataFrame | None:
    cache = RAW / f"{season}_{league}.csv"
    current = season == season_code()
    if cache.exists() and not (force or current):
        return pd.read_csv(cache, low_memory=False)
    r = http_get(f"{FD_BASE}/mmz4281/{season}/{league}.csv")
    if r is None:
        if cache.exists():
            return pd.read_csv(cache, low_memory=False)
        log.warning("no history for %s %s", league, season)
        return None
    df = _read_csv_bytes(r.content)
    if df is None or df.empty or "HomeTeam" not in df.columns:
        return None
    df["Div"] = league
    df = df[[c for c in KEEP if c in df.columns]].copy()
    df["Season"] = season
    df.to_csv(cache, index=False)
    return df


def fetch_history(seasons: list[str]) -> pd.DataFrame:
    frames = []
    for s in seasons:
        for lg in LEAGUES:
            df = fetch_league_season(lg, s)
            if df is not None and len(df):
                frames.append(df)
    if not frames:
        log.warning("no history downloaded; falling back to local cache")
        return load_cached_history(seasons)
    return _normalize_history(pd.concat(frames, ignore_index=True))


# ---------------------------------------------------------------- Understat xG
def fetch_understat(league_key: str, year: int) -> list[dict]:
    cache = RAW / f"understat_{league_key}_{year}.json"
    past = year < season_start_year(season_code())
    if cache.exists() and past:
        return json.loads(cache.read_text(encoding="utf-8"))
    r = http_get(f"https://understat.com/getLeagueData/{league_key}/{year}",
                 headers={"X-Requested-With": "XMLHttpRequest",
                          "Referer": f"https://understat.com/league/{league_key}/{year}"})
    out = []
    if r is not None:
        try:
            data = r.json()
            for m in data.get("dates", []):
                if not m.get("isResult"):
                    continue
                out.append({"date": m["datetime"][:10], "home": m["h"]["title"], "away": m["a"]["title"],
                            "hxg": float(m["xG"]["h"]), "axg": float(m["xG"]["a"])})
            (RAW / f"understat_players_{league_key}_{year}.json").write_text(
                json.dumps(data.get("players", [])), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            log.warning("understat parse failed for %s %s: %s", league_key, year, e)
    if out:
        cache.write_text(json.dumps(out), encoding="utf-8")
    elif cache.exists():
        out = json.loads(cache.read_text(encoding="utf-8"))
    return out


def merge_understat(hist: pd.DataFrame) -> pd.DataFrame:
    """Fill missing HxG/AxG for top-5 leagues from Understat (matched by date +/-1 day and team name)."""
    if "HxG" not in hist.columns:
        hist["HxG"] = np.nan
        hist["AxG"] = np.nan
    hist["xGSource"] = np.where(hist["HxG"].notna(), "fd", None)
    for lg, meta in LEAGUES.items():
        key = meta[3]
        if not key:
            continue
        for season in hist.loc[hist["Div"] == lg, "Season"].unique():
            rows = hist.index[(hist["Div"] == lg) & (hist["Season"] == season) & hist["HxG"].isna()]
            if len(rows) == 0:
                continue
            us = fetch_understat(key, season_start_year(season))
            if not us:
                continue
            us_teams = {m["home"] for m in us} | {m["away"] for m in us}
            fd_teams = set(hist.loc[rows, "HomeTeam"]) | set(hist.loc[rows, "AwayTeam"])
            tmap = {t: match_name(t, us_teams) for t in fd_teams}
            unmatched = [t for t, v in tmap.items() if v is None]
            if unmatched:
                log.info("understat %s %s unmatched teams: %s", lg, season, unmatched)
            idx = {(m["date"], m["home"], m["away"]): m for m in us}
            filled = 0
            for i in rows:
                h, a = tmap.get(hist.at[i, "HomeTeam"]), tmap.get(hist.at[i, "AwayTeam"])
                if not h or not a:
                    continue
                d = hist.at[i, "Date"]
                for off in (0, -1, 1):
                    m = idx.get(((d + pd.Timedelta(days=off)).strftime("%Y-%m-%d"), h, a))
                    if m:
                        hist.at[i, "HxG"], hist.at[i, "AxG"] = m["hxg"], m["axg"]
                        hist.at[i, "xGSource"] = "understat"
                        filled += 1
                        break
            log.info("understat %s %s: filled xG for %d/%d matches", lg, season, filled, len(rows))
    return hist


# ---------------------------------------------------------------- ClubElo
def fetch_clubelo(date: dt.date | None = None) -> pd.DataFrame:
    date = date or dt.date.today()
    for back in range(4):
        d = date - dt.timedelta(days=back)
        r = http_get(f"http://api.clubelo.com/{d.isoformat()}")
        if r is not None and r.text.startswith("Rank"):
            df = pd.read_csv(io.StringIO(r.text))
            df.to_csv(DATA / "clubelo.csv", index=False)
            log.info("clubelo: %d clubs (%s)", len(df), d)
            return df
    ce_path = DATA / "clubelo.csv"
    if ce_path.exists():
        log.warning("ClubElo unavailable; reusing cached %s", ce_path.name)
        return pd.read_csv(ce_path)
    log.warning("ClubElo unavailable; the built-in Elo will be used on its own")
    return pd.DataFrame()


def run(today: dt.date | None = None) -> dict:
    today = today or dt.date.today()
    fixtures = fetch_fixtures(today=today)
    # six seasons: the ML layer was trained on Elo/form built from the same span
    seasons = [season_code(today, k) for k in range(-5, 1)]
    hist = fetch_history(seasons)
    if len(hist):
        hist = merge_understat(hist)
        hist.to_csv(DATA / "history.csv", index=False)
    elo = fetch_clubelo(today)
    log.info("history: %d matches", len(hist))
    return {"fixtures": fixtures, "history": hist, "clubelo": elo}


if __name__ == "__main__":
    run()
