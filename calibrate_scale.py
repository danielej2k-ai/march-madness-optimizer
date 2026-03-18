#!/usr/bin/env python3
"""
Calibrate MODEL_SCALE for the logistic win-probability model.

Uses NCAA tournament game outcomes (2010-2025) from Sports-Reference
paired with Bart Torvik end-of-season AdjEM ratings.

Finds the scale s that maximizes sum of log P(winner wins) across all games,
where P(a beats b) = 1 / (1 + exp(-(adjEM_a - adjEM_b) / s))

Usage:
  python3 calibrate_scale.py          # fetch + calibrate (caches data)
  python3 calibrate_scale.py --rerun  # delete cache and re-fetch everything
"""

import csv
import io
import json
import math
import re
import sys
import time
import urllib.request
from difflib import get_close_matches
from pathlib import Path

CACHE_DIR = Path(__file__).parent / "calibration_cache"
YEARS     = list(range(2010, 2026))   # skip 2020 (COVID) below
HEADERS   = {"User-Agent": "Mozilla/5.0 (compatible; research/calibration tool)"}
RATE_WAIT = 1.2   # seconds between outbound requests


# ── Helpers ───────────────────────────────────────────────────────────────────

def fetch(url: str, cache_file: Path) -> str:
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8", errors="ignore")
    req  = urllib.request.Request(url, headers=HEADERS)
    text = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="ignore")
    cache_file.write_text(text, encoding="utf-8")
    time.sleep(RATE_WAIT)
    return text


def load_torvik_ratings(year: int) -> dict[str, float]:
    """Return {team_name: adjEM} from Torvik end-of-season CSV."""
    url   = f"https://barttorvik.com/{year}_team_results.csv"
    cache = CACHE_DIR / f"torvik_{year}.csv"
    text  = fetch(url, cache)
    out   = {}
    for row in csv.DictReader(io.StringIO(text)):
        name = (row.get("team") or "").strip()
        try:
            adjoe = float(row["adjoe"])
            adjde = float(row["adjde"])
            out[name] = round(adjoe - adjde, 4)
        except (KeyError, ValueError):
            pass
    return out


def parse_sref_bracket(html: str) -> list[tuple[str, str]]:
    """
    Parse Sports-Reference bracket HTML.
    Returns list of (winner_name, loser_name) for every completed game.
    The winner div has class="winner"; loser div has no such class.
    """
    games = []
    # Each game block is delimited by <!-- game -->
    for block in re.split(r"<!-- game -->", html):
        # Extract all team rows: (has_winner_class, team_name)
        # Pattern: <div[ class="winner"]> ... <a href="/cbb/schools/...">Name</a>
        team_divs = re.findall(
            r'<div(?: class="winner")?>'      # opening div (winner or plain)
            r'(?:(?!</div>).)*?'               # content (non-greedy)
            r'<a href="/cbb/schools/[^"]*"[^>]*>([^<]+)</a>',
            block, re.DOTALL
        )
        winner_divs = re.findall(
            r'<div class="winner">(?:(?!</div>).)*?'
            r'<a href="/cbb/schools/[^"]*"[^>]*>([^<]+)</a>',
            block, re.DOTALL
        )
        if not winner_divs:
            continue
        winner = winner_divs[0].strip()
        all_teams = [m.strip() for m in re.findall(
            r'<a href="/cbb/schools/[^"]*"[^>]*>([^<]+)</a>', block
        ) if len(m.strip()) > 2]
        losers = [t for t in all_teams if t != winner]
        if losers:
            games.append((winner, losers[0]))
    return games


# ── Name normalisation & matching ─────────────────────────────────────────────

_NORM = {
    "uconn": "connecticut", "unc": "north carolina",
    "ucf": "central florida", "ucsb": "uc santa barbara",
    "uncw": "unc wilmington", "utep": "texas el paso",
    "utsa": "texas san antonio", "lsu": "louisiana state",
    "usc": "southern california", "uab": "alabama birmingham",
    "vcu": "virginia commonwealth", "byu": "brigham young",
    "smu": "southern methodist", "tcu": "texas christian",
    "ole miss": "mississippi", "pitt": "pittsburgh",
    "n.c. state": "nc state", "miami (oh)": "miami ohio",
    "miami (fl)": "miami florida", "miami fl": "miami florida",
    "fau": "florida atlantic", "fiu": "florida international",
    "niu": "northern illinois", "liu": "long island university",
    "csun": "cal state northridge", "umbc": "maryland baltimore county",
    "a&m": "am", "st.": "state", "st ": "state ",
}

def _norm(name: str) -> str:
    n = name.lower().strip()
    for k, v in _NORM.items():
        n = n.replace(k, v)
    n = re.sub(r"[^a-z0-9 ]", "", n)
    n = re.sub(r"\s+", " ", n).strip()
    return n


def match_name(sref_name: str, torvik_names: list[str]) -> str | None:
    key = _norm(sref_name)
    norm_map = {_norm(t): t for t in torvik_names}
    if key in norm_map:
        return norm_map[key]
    # fuzzy
    hits = get_close_matches(key, list(norm_map.keys()), n=1, cutoff=0.78)
    if hits:
        return norm_map[hits[0]]
    return None


# ── Log-likelihood ─────────────────────────────────────────────────────────────

def win_prob(em_a: float, em_b: float, scale: float) -> float:
    return 1.0 / (1.0 + math.exp(-(em_a - em_b) / scale))


def log_likelihood(scale: float, matchups: list[tuple[float, float]]) -> float:
    ll = 0.0
    for em_w, em_l in matchups:
        p  = win_prob(em_w, em_l, scale)
        ll += math.log(max(p, 1e-12))
    return ll


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if "--rerun" in sys.argv and CACHE_DIR.exists():
        import shutil
        shutil.rmtree(CACHE_DIR)
        print("Cache cleared.")
    CACHE_DIR.mkdir(exist_ok=True)

    all_matchups: list[tuple[float, float]] = []
    unmatched: list[tuple[int, str]] = []
    year_stats = {}

    for year in YEARS:
        if year == 2020:
            continue   # no tournament

        print(f"  {year} ", end="", flush=True)

        # --- Torvik ratings ---
        try:
            ratings = load_torvik_ratings(year)
        except Exception as e:
            print(f"[Torvik error: {e}]")
            continue

        # --- Sports-Reference bracket ---
        url   = f"https://www.sports-reference.com/cbb/postseason/{year}-ncaa.html"
        cache = CACHE_DIR / f"sref_{year}.html"
        try:
            html = fetch(url, cache)
        except Exception as e:
            print(f"[SRef error: {e}]")
            continue

        games    = parse_sref_bracket(html)
        t_names  = list(ratings.keys())
        found    = 0
        notfound = 0

        for winner_s, loser_s in games:
            wt = match_name(winner_s, t_names)
            lt = match_name(loser_s,  t_names)
            if wt and lt:
                all_matchups.append((ratings[wt], ratings[lt]))
                found += 1
            else:
                notfound += 1
                if not wt:
                    unmatched.append((year, winner_s))
                if not lt:
                    unmatched.append((year, loser_s))

        year_stats[year] = {"games": len(games), "matched": found, "missed": notfound}
        print(f"{found}/{len(games)}", flush=True)

    print(f"\nTotal matched games: {len(all_matchups)}")

    if unmatched:
        print(f"\nUnmatched names ({len(unmatched)}) — first 20:")
        for yr, nm in unmatched[:20]:
            print(f"  {yr}: {nm!r}")

    if len(all_matchups) < 100:
        print("\nNot enough data for reliable calibration. Exiting.")
        sys.exit(1)

    # --- Grid search over scale values ---
    print("\nCalibrating MODEL_SCALE...")
    best_scale, best_ll = None, float("-inf")
    grid = []
    for i in range(40, 251):      # 4.0 to 25.0 in steps of 0.1
        s  = i / 10.0
        ll = log_likelihood(s, all_matchups)
        grid.append((s, ll))
        if ll > best_ll:
            best_ll    = ll
            best_scale = s

    print(f"\n  Optimal MODEL_SCALE = {best_scale}")
    print(f"  Log-likelihood      = {best_ll:.1f}  ({len(all_matchups)} games)")
    print(f"\n  Sensitivity (±3.0 around optimum):")
    for s, ll in grid:
        if abs(s - best_scale) <= 3.0:
            marker = "  <-- BEST" if s == best_scale else ""
            print(f"    scale={s:5.1f}   ll={ll:10.2f}{marker}")

    # --- Save results ---
    out = {
        "optimal_scale":  best_scale,
        "n_games":        len(all_matchups),
        "years_used":     [y for y in YEARS if y != 2020],
        "log_likelihood": best_ll,
        "year_stats":     year_stats,
        "grid":           [[s, ll] for s, ll in grid],
    }
    results_path = Path(__file__).parent / "calibration_results.json"
    results_path.write_text(json.dumps(out, indent=2))
    print(f"\nFull results saved to {results_path.name}")
    print(f"\n>>> Update MODEL_SCALE in bracket_optimizer.py to {best_scale} <<<")


if __name__ == "__main__":
    main()
