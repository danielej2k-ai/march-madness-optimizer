#!/usr/bin/env python3
"""
2026 March Madness Bracket Optimizer
=====================================
Maximizes your expected score via Monte Carlo simulation.

Scoring:  R1=10  R2=20  R3=40  R4=80  R5=160  R6=320  (no upset bonus)

Probability sources (hybrid approach):
  Round 1  → The Odds API (real moneylines, devigged)
             Falls back to model if ODDS_API_KEY is unset or game not found.
  Rounds 2+ → Logistic model on Bart Torvik AdjEM values
              (AdjO − AdjD, schedule-adjusted; scale=11.5)

To use The Odds API:
  1. Get a free key at https://the-odds-api.com  (500 req/month free)
  2. Set env var:  export ODDS_API_KEY="your_key_here"
     OR paste it into ODDS_API_KEY below.

Play-in winners (higher-rated team):
  West  R11 : NC State  over Texas        (AdjEM 19.5 vs 17.7)
  Midwest R16: UMBC     over Howard        (AdjEM -1.6 vs -2.8 → UMBC used)
  South R16 : Lehigh    over Prairie View  (AdjEM -10.2 vs -10.0 → coin-flip; Lehigh used)
  Midwest R11: SMU      over Miami (OH)    (AdjEM 18.0 vs 9.1)

  *** UPDATE play-in picks below once games are played on Mar 17-18 ***

Ratings: Bart Torvik 2025-26 AdjEM values (AdjO − AdjD, schedule-adjusted).
  Extracted from 2026 NCAA Tournament Guide PDF and cached in team_ratings_cache.json.
"""

import math
import os
import random
import sys
import urllib.request
import json
from dataclasses import dataclass
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────

N_SIMULATIONS = 200_000
RANDOM_SEED   = 42          # set to None for a different run each time

# Paste your key here OR set the ODDS_API_KEY environment variable.
ODDS_API_KEY  = os.getenv("ODDS_API_KEY", "")

# Odds cache file — loaded automatically; only refreshed with --refresh-odds
ODDS_CACHE_FILE = Path(__file__).parent / "r1_odds_cache.json"

# ESPN Tournament Challenge pick % cache — refreshed with --refresh-picks
PICK_PCTS_CACHE_FILE = Path(__file__).parent / "pick_pcts_cache.json"
ESPN_GAMBIT_URL = (
    "https://gambit-api.fantasy.espn.com/apis/v1/challenges"
    "/tournament-challenge-bracket-2026"
)

# Scale factor for the logistic win-prob model.
# 7.4 calibrated empirically from 911 NCAA tournament games (2010-2025)
# via MLE on Bart Torvik AdjEM ratings. See calibrate_scale.py.
MODEL_SCALE   = 7.4

# Team ratings cache (Torvik AdjEM extracted from 2026 NCAA Tournament Guide PDF)
RATINGS_CACHE_FILE = Path(__file__).parent / "team_ratings_cache.json"

# ── Scoring modes ──────────────────────────────────────────────────────────────
# "standard"   : fixed points that double each round, starting at 10
#                R1=10, R2=20, R3=40, R4=80, R5=160, R6=320
# "seed_bonus" : base doubles each round (starting at 1) PLUS winner's seed
#                R1 = 1+seed, R2 = 2+seed, R3 = 4+seed, ... R6 = 32+seed
SCORING_MODES = ("standard", "seed_bonus")

STANDARD_BASE = {1: 10, 2: 20, 3: 40, 4: 80, 5: 160, 6: 320}
SEED_BASE     = {1: 1,  2: 2,  3: 4,  4: 8,  5: 16,  6: 32}

ROUND_NAMES = {
    1: "Round of 64",
    2: "Round of 32",
    3: "Sweet 16",
    4: "Elite 8",
    5: "Final Four",
    6: "Championship",
}


def get_points(rnd: int, seed: int, mode: str) -> float:
    """Points earned for correctly picking a team to win a given round."""
    if mode == "standard":
        return STANDARD_BASE[rnd]
    else:  # seed_bonus
        return SEED_BASE[rnd] + seed

# ── Data Model ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Team:
    name:   str
    seed:   int
    region: str
    rating: float   # Bart Torvik AdjEM (AdjO − AdjD, schedule-adjusted)

    def __str__(self):
        return f"({self.seed}) {self.name}"


# ── 2026 Tournament Field ─────────────────────────────────────────────────────
# Ratings: Bart Torvik 2025-26 AdjEM (AdjO − AdjD, schedule-adjusted).
# Extracted from 2026 NCAA Tournament Guide PDF; cached in team_ratings_cache.json.

# fmt: off
T: dict[str, Team] = {
    # ── EAST (1-seed: Duke) ───────────────────────────────────────────────────
    "Duke":            Team("Duke",            1,  "East",   37.3),
    "UConn":           Team("UConn",           2,  "East",   28.1),
    "Michigan State":  Team("Michigan State",  3,  "East",   26.7),
    "Kansas":          Team("Kansas",          4,  "East",   23.5),
    "St. John's":      Team("St. John's",      5,  "East",   25.7),
    "Louisville":      Team("Louisville",      6,  "East",   25.8),
    "UCLA":            Team("UCLA",            7,  "East",   22.7),
    "Ohio State":      Team("Ohio State",      8,  "East",   23.6),
    "TCU":             Team("TCU",             9,  "East",   15.1),
    "UCF":             Team("UCF",            10,  "East",   14.3),
    "South Florida":   Team("South Florida",  11,  "East",   15.4),
    "Northern Iowa":   Team("Northern Iowa",  12,  "East",   11.1),
    "Cal Baptist":     Team("Cal Baptist",    13,  "East",    7.2),
    "North Dakota St": Team("North Dakota St",14,  "East",    5.5),
    "Furman":          Team("Furman",         15,  "East",   -2.1),
    "Siena":           Team("Siena",          16,  "East",   -1.6),

    # ── WEST (1-seed: Arizona) ────────────────────────────────────────────────
    "Arizona":         Team("Arizona",         1,  "West",   35.5),
    "Purdue":          Team("Purdue",           2,  "West",   33.0),
    "Gonzaga":         Team("Gonzaga",          3,  "West",   26.3),
    "Arkansas":        Team("Arkansas",         4,  "West",   26.2),
    "Wisconsin":       Team("Wisconsin",        5,  "West",   25.6),
    "BYU":             Team("BYU",              6,  "West",   20.4),
    "Miami FL":        Team("Miami FL",         7,  "West",   19.6),
    "Villanova":       Team("Villanova",        8,  "West",   19.1),
    "Utah State":      Team("Utah State",       9,  "West",   20.9),
    "Missouri":        Team("Missouri",        10,  "West",   16.9),
    "NC State":        Team("NC State",        11,  "West",   19.5),  # play-in winner
    "High Point":      Team("High Point",      12,  "West",    8.2),
    "Hawaii":          Team("Hawaii",          13,  "West",    5.1),
    "Kennesaw State":  Team("Kennesaw State",  14,  "West",    1.3),
    "Queens":          Team("Queens",          15,  "West",   -2.5),
    "LIU":             Team("LIU",             16,  "West",   -6.2),

    # ── MIDWEST (1-seed: Michigan) ────────────────────────────────────────────
    "Michigan":        Team("Michigan",         1,  "Midwest",  36.6),
    "Iowa State":      Team("Iowa State",       2,  "Midwest",  31.2),
    "Virginia":        Team("Virginia",         3,  "Midwest",  26.4),
    "Alabama":         Team("Alabama",          4,  "Midwest",  26.7),
    "Texas Tech":      Team("Texas Tech",       5,  "Midwest",  27.5),
    "Tennessee":       Team("Tennessee",        6,  "Midwest",  26.0),
    "Kentucky":        Team("Kentucky",         7,  "Midwest",  19.9),
    "Georgia":         Team("Georgia",          8,  "Midwest",  19.5),
    "Saint Louis":     Team("Saint Louis",      9,  "Midwest",  17.4),
    "Santa Clara":     Team("Santa Clara",     10,  "Midwest",  21.3),
    "SMU":             Team("SMU",             11,  "Midwest",  18.0),  # play-in winner
    "Akron":           Team("Akron",           12,  "Midwest",  11.9),
    "Hofstra":         Team("Hofstra",         13,  "Midwest",   8.2),
    "Wright State":    Team("Wright State",    14,  "Midwest",   3.4),
    "Tennessee State": Team("Tennessee State", 15,  "Midwest",  -4.1),
    "UMBC":            Team("UMBC",            16,  "Midwest",  -1.6),  # play-in winner

    # ── SOUTH (1-seed: Florida) ───────────────────────────────────────────────
    "Florida":         Team("Florida",          1,  "South",  33.8),
    "Houston":         Team("Houston",          2,  "South",  33.0),
    "Illinois":        Team("Illinois",         3,  "South",  33.7),
    "Nebraska":        Team("Nebraska",         4,  "South",  23.8),
    "Vanderbilt":      Team("Vanderbilt",       5,  "South",  28.1),
    "North Carolina":  Team("North Carolina",   6,  "South",  21.4),
    "Saint Mary's":    Team("Saint Mary's",     7,  "South",  21.8),
    "Clemson":         Team("Clemson",          8,  "South",  19.5),
    "Iowa":            Team("Iowa",             9,  "South",  21.9),
    "Texas A&M":       Team("Texas A&M",       10,  "South",  18.5),
    "VCU":             Team("VCU",             11,  "South",  16.2),
    "McNeese State":   Team("McNeese State",   12,  "South",  11.0),
    "Troy":            Team("Troy",            13,  "South",   1.7),
    "Penn":            Team("Penn",            14,  "South",   1.2),
    "Idaho":           Team("Idaho",           15,  "South",   2.6),
    "Lehigh":          Team("Lehigh",          16,  "South",  -10.2),  # play-in winner
}
# fmt: on


# ── Bracket Structure ─────────────────────────────────────────────────────────
# Seed order within each region: (1,16) (8,9) (5,12) (4,13) (6,11) (3,14) (7,10) (2,15)
# This produces the correct R2/Sweet 16/Elite 8 matchup paths.
# Final Four: South vs West  |  East vs Midwest

def build_bracket() -> list[Team]:
    def region_order(seeds: dict[int, str]) -> list[Team]:
        order = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]
        return [T[seeds[s]] for s in order]

    south = region_order({
        1: "Florida",    2: "Houston",        3: "Illinois",  4: "Nebraska",
        5: "Vanderbilt", 6: "North Carolina",  7: "Saint Mary's", 8: "Clemson",
        9: "Iowa",      10: "Texas A&M",      11: "VCU",     12: "McNeese State",
       13: "Troy",      14: "Penn",           15: "Idaho",   16: "Lehigh",
    })
    west = region_order({
        1: "Arizona",    2: "Purdue",    3: "Gonzaga",       4: "Arkansas",
        5: "Wisconsin",  6: "BYU",       7: "Miami FL",      8: "Villanova",
        9: "Utah State", 10: "Missouri", 11: "NC State",     12: "High Point",
       13: "Hawaii",    14: "Kennesaw State", 15: "Queens",  16: "LIU",
    })
    east = region_order({
        1: "Duke",         2: "UConn",           3: "Michigan State", 4: "Kansas",
        5: "St. John's",   6: "Louisville",      7: "UCLA",          8: "Ohio State",
        9: "TCU",         10: "UCF",             11: "South Florida",12: "Northern Iowa",
       13: "Cal Baptist", 14: "North Dakota St", 15: "Furman",       16: "Siena",
    })
    midwest = region_order({
        1: "Michigan",    2: "Iowa State",   3: "Virginia",        4: "Alabama",
        5: "Texas Tech",  6: "Tennessee",    7: "Kentucky",        8: "Georgia",
        9: "Saint Louis", 10: "Santa Clara", 11: "SMU",            12: "Akron",
       13: "Hofstra",    14: "Wright State", 15: "Tennessee State", 16: "UMBC",
    })

    # South(0-15) | West(16-31) | East(32-47) | Midwest(48-63)
    return south + west + east + midwest


# ── Win Probability (model) ────────────────────────────────────────────────────

def model_win_prob(a: Team, b: Team) -> float:
    """P(a beats b) via logistic on net-rating difference."""
    return 1.0 / (1.0 + math.exp(-(a.rating - b.rating) / MODEL_SCALE))


# ── The Odds API — Round 1 Probabilities ─────────────────────────────────────

def _american_to_prob(american: float) -> float:
    if american > 0:
        return 100.0 / (american + 100.0)
    else:
        return abs(american) / (abs(american) + 100.0)


def _devig(p_a: float, p_b: float) -> tuple[float, float]:
    total = p_a + p_b
    return p_a / total, p_b / total


def _fetch_from_api(bracket: list[Team]) -> dict[str, dict]:
    """
    Hit The Odds API and return raw result dict keyed by sorted team-name pair.
    Stored format: {"TeamA|TeamB": {"teams": [a, b], "probs": [p_a, p_b], "source": "odds"}}
    Teams are stored alphabetically so lookups are deterministic.
    """
    if not ODDS_API_KEY:
        print("  [odds] ODDS_API_KEY not set — skipping API fetch.")
        return {}

    url = (
        "https://api.the-odds-api.com/v4/sports/basketball_ncaab/odds"
        f"?apiKey={ODDS_API_KEY}"
        "&regions=us&markets=h2h&oddsFormat=american"
        "&bookmakers=draftkings,fanduel,betmgm,caesars,pointsbet"
    )
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            games = json.loads(resp.read())
    except Exception as e:
        print(f"  [odds] API call failed ({e}).")
        return {}

    bracket_names = {t.name.lower(): t.name for t in bracket}
    result: dict[str, dict] = {}

    for game in games:
        if not game.get("bookmakers"):
            continue
        lines: dict[str, list[float]] = {}
        for book in game["bookmakers"]:
            for market in book.get("markets", []):
                if market["key"] != "h2h":
                    continue
                for outcome in market["outcomes"]:
                    lines.setdefault(outcome["name"], []).append(outcome["price"])
        if len(lines) != 2:
            continue

        api_names = list(lines.keys())
        avg_odds  = {n: sum(v) / len(v) for n, v in lines.items()}
        matched   = {}
        for api_name in api_names:
            for bkey, bname in bracket_names.items():
                if bkey in api_name.lower() or api_name.lower() in bkey:
                    matched[api_name] = bname
                    break
        if len(matched) != 2:
            continue

        api_a, api_b = api_names
        name_a, name_b = matched[api_a], matched[api_b]
        raw_a = _american_to_prob(avg_odds[api_a])
        raw_b = _american_to_prob(avg_odds[api_b])
        p_a, p_b = _devig(raw_a, raw_b)

        # Store alphabetically so lookup is deterministic
        sorted_names = sorted([name_a, name_b])
        p_first  = p_a if name_a == sorted_names[0] else p_b
        p_second = 1.0 - p_first
        cache_key = f"{sorted_names[0]}|{sorted_names[1]}"
        result[cache_key] = {"teams": sorted_names, "probs": [p_first, p_second]}
        print(f"  [odds] {sorted_names[0]} vs {sorted_names[1]}:  {p_first:.1%} / {p_second:.1%}")

    print(f"  [odds] Fetched {len(result)} matchups from API.")
    return result


def load_r1_odds(bracket: list[Team], refresh: bool = False) -> dict[str, dict]:
    """
    Load R1 odds from cache file. If cache is missing or refresh=True, fetch from API.
    Cache is a plain JSON file at ODDS_CACHE_FILE.
    """
    if not refresh and ODDS_CACHE_FILE.exists():
        data = json.loads(ODDS_CACHE_FILE.read_text())
        print(f"  [odds] Loaded {len(data)} matchups from cache ({ODDS_CACHE_FILE.name}).")
        return data

    print("  [odds] Fetching fresh odds from The Odds API...")
    data = _fetch_from_api(bracket)
    if data:
        ODDS_CACHE_FILE.write_text(json.dumps(data, indent=2))
        print(f"  [odds] Saved to {ODDS_CACHE_FILE.name}.")
    return data


def r1_prob_for(a: Team, b: Team, odds_cache: dict[str, dict]) -> tuple[float, str]:
    """
    Return (P(a wins), source) for a Round 1 matchup.
    source is 'odds' or 'model'.
    """
    sorted_names = sorted([a.name, b.name])
    key = f"{sorted_names[0]}|{sorted_names[1]}"
    if key in odds_cache:
        entry = odds_cache[key]
        idx   = entry["teams"].index(a.name)
        return entry["probs"][idx], "odds"
    return model_win_prob(a, b), "model"


# ── Simulation ────────────────────────────────────────────────────────────────

def simulate(
    bracket: list[Team],
    odds_cache: dict[str, dict],
    n: int = N_SIMULATIONS,
) -> dict[str, list[float]]:
    """
    Monte Carlo simulation.
    Round 1 uses betting odds where available; rounds 2–6 use the model.
    Returns {team_name: [_, p_r1, p_r2, p_r3, p_r4, p_r5, p_r6]}
    """
    win_counts: dict[str, list[int]] = {t.name: [0] * 7 for t in bracket}

    for _ in range(n):
        current = list(bracket)
        rnd = 1
        while len(current) > 1:
            nxt: list[Team] = []
            for i in range(0, len(current), 2):
                a, b = current[i], current[i + 1]
                if rnd == 1:
                    p_a, _ = r1_prob_for(a, b, odds_cache)
                else:
                    p_a = model_win_prob(a, b)
                winner = a if random.random() < p_a else b
                win_counts[winner.name][rnd] += 1
                nxt.append(winner)
            current = nxt
            rnd += 1

    return {name: [c / n for c in counts] for name, counts in win_counts.items()}


# ── Optimizer ─────────────────────────────────────────────────────────────────

def optimize(
    bracket: list[Team],
    probs:   dict[str, list[float]],
    scoring: str = "standard",
) -> tuple[dict[int, list[tuple[Team, Team, Team]]], float]:
    """
    DP-optimal bracket: maximizes total expected score across all 6 rounds.

    The old greedy approach only considered the current-round EV when making
    each pick, missing cases where a slight underdog in round R is worthwhile
    because of dramatically better prospects in rounds R+1, R+2, … (e.g.
    weaker half of the bracket, or a favourable R2 matchup).

    Algorithm — divide-and-conquer DP over the bracket tree:
      For each sub-bracket of 2^k teams, compute the maximum total EV
      achievable given each of the 2^k teams winning that sub-bracket.

      Key insight: with marginal win probabilities, the optimal picks for
      the left half of a sub-bracket are independent of the optimal picks
      for the right half (probs[T][rnd] doesn't depend on who T faces).
      So we can maximise each half separately before combining, giving an
      O(n log n) algorithm that is globally optimal.

    Assumption: `bracket` length is a power of 2 (always true for 64 teams).

    Returns:
      picks    — {round: [(team_a, team_b, winner), ...]}  in bracket order
      total_ev — maximum achievable expected score
    """

    def _pts(r: int, seed: int) -> float:
        return get_points(r, seed, scoring)

    def _merge(a: dict, b: dict) -> dict:
        """Merge two picks dicts (disjoint game sets) into one new dict."""
        out: dict = {}
        for r, games in a.items():
            out.setdefault(r, []).extend(games)
        for r, games in b.items():
            out.setdefault(r, []).extend(games)
        return out

    # Candidates type: {Team: (total_sub_ev, picks_dict)}
    # total_sub_ev = max EV achievable inside this sub-bracket if `team` wins it.
    def dp(teams: list[Team]) -> dict:
        if len(teams) == 2:
            a, b = teams
            ev_a = probs[a.name][1] * _pts(1, a.seed)
            ev_b = probs[b.name][1] * _pts(1, b.seed)
            return {
                a: (ev_a, {1: [(a, b, a)]}),
                b: (ev_b, {1: [(a, b, b)]}),
            }

        mid     = len(teams) // 2
        rnd     = int(math.log2(len(teams)))   # round of sub-bracket's top game
        L_cands = dp(teams[:mid])
        R_cands = dp(teams[mid:])

        # Best-EV winner and picks for each half (independent of other half)
        best_L_team = max(L_cands, key=lambda t: L_cands[t][0])
        best_R_team = max(R_cands, key=lambda t: R_cands[t][0])
        best_L_ev, best_L_picks = L_cands[best_L_team]
        best_R_ev, best_R_picks = R_cands[best_R_team]

        result: dict = {}

        # Scenario A: a left-half team wins round `rnd`.
        # The right half is played optimally regardless of who the left winner
        # is (marginal probs are independent), so right sub-EV = best_R_ev.
        for l_team, (l_ev, l_picks) in L_cands.items():
            top_ev = probs[l_team.name][rnd] * _pts(rnd, l_team.seed)
            merged = _merge(l_picks, best_R_picks)
            merged.setdefault(rnd, []).append((l_team, best_R_team, l_team))
            result[l_team] = (l_ev + best_R_ev + top_ev, merged)

        # Scenario B: a right-half team wins round `rnd`.
        # Left sub-EV = best_L_ev, independent of who the right winner is.
        for r_team, (r_ev, r_picks) in R_cands.items():
            top_ev = probs[r_team.name][rnd] * _pts(rnd, r_team.seed)
            merged = _merge(best_L_picks, r_picks)
            merged.setdefault(rnd, []).append((best_L_team, r_team, r_team))
            result[r_team] = (best_L_ev + r_ev + top_ev, merged)

        return result

    candidates  = dp(bracket)
    best_team   = max(candidates, key=lambda t: candidates[t][0])
    total_ev, picks = candidates[best_team]
    return picks, total_ev


# ── Output ────────────────────────────────────────────────────────────────────

def _scoring_label(mode: str) -> str:
    if mode == "standard":
        return "R1=10 → R2=20 → R3=40 → R4=80 → R5=160 → R6=320  (fixed)"
    else:
        return "R1=1+seed → R2=2+seed → R3=4+seed → R4=8+seed → R5=16+seed → R6=32+seed"


def print_full_bracket(
    picks:      dict[int, list[tuple[Team, Team, Team]]],
    probs:      dict[str, list[float]],
    total_ev:   float,
    odds_cache: dict[str, dict],
    n_cached:   int,
    scoring:    str = "standard",
) -> None:
    w = 108
    print("\n" + "=" * w)
    print("   2026 MARCH MADNESS — OPTIMAL BRACKET (DP-MAXIMIZED EXPECTED SCORE)")
    print("=" * w)
    print(f"   Scoring : {_scoring_label(scoring)}")
    print(f"   Model   : Torvik AdjEM, logistic scale={MODEL_SCALE} (MLE-calibrated, 911 tourney games)")
    print(f"   R1 odds : {n_cached} games from cache  |  remaining games use model")
    print(f"   Sims    : {N_SIMULATIONS:,}  |  Expected Score: {total_ev:.1f}")
    print("=" * w)

    hdr = (
        f"  {'PICK':<26}  {'vs OPPONENT':<26}  "
        f"{'SRC':>5}  {'RTG✓':>6}  {'RTG✗':>6}  "
        f"{'H2H%':>6}  {'P(RND)':>7}  {'PTS✓':>5}  {'PTS✗':>5}  {'EV✓':>6}  {'EV✗':>6}"
    )
    sep = "  " + "─" * (len(hdr) - 2)

    for rnd in range(1, 7):
        rname = ROUND_NAMES[rnd]
        games = picks[rnd]
        print(f"\n{'─'*w}")
        print(f"  {rname.upper()}  —  {len(games)} games")
        print(f"{'─'*w}")
        print(hdr)
        print(sep)

        for a, b, winner in games:
            loser = b if winner is a else a

            if rnd == 1:
                h2h_winner, src = r1_prob_for(winner, loser, odds_cache)
            else:
                h2h_winner = model_win_prob(winner, loser)
                src = "model"

            p_win   = probs[winner.name][rnd]
            p_lose  = probs[loser.name][rnd]
            pts_win = get_points(rnd, winner.seed, scoring)
            pts_los = get_points(rnd, loser.seed, scoring)
            ev_win  = p_win  * pts_win
            ev_lose = p_lose * pts_los

            region_tag = f" [{winner.region}]" if rnd == 1 else ""

            print(
                f"  ✓ {str(winner):<24}  vs {str(loser):<24}  "
                f"{src:>5}  {winner.rating:>6.1f}  {loser.rating:>6.1f}  "
                f"{h2h_winner:>6.1%}  {p_win:>7.1%}  "
                f"{pts_win:>5.0f}  {pts_los:>5.0f}  {ev_win:>6.2f}  {ev_lose:>6.2f}"
                f"{region_tag}"
            )

        if rnd == 5:
            print(f"\n  South/West half  vs  East/Midwest half")

    champion = picks[6][0][2]
    print(f"\n{'═'*w}")
    print(f"  ★  CHAMPION: {champion}  (P={probs[champion.name][6]:.1%})")
    print(f"{'═'*w}")
    print()
    print("  Column guide:")
    print("    SRC     = odds (betting lines, devigged) or model (logistic on net ratings)")
    print("    RTG✓/✗  = Sports-Ref net rating for picked / opponent")
    print("    H2H%    = head-to-head win probability for this specific matchup")
    print("    P(RND)  = P(team wins this round, simulation-adjusted)")
    print("    PTS✓/✗  = points awarded if you pick winner / opponent correctly")
    print("    EV✓/✗   = P(RND) × PTS — expected score for each possible pick")
    print()


def print_win_probs(probs: dict[str, list[float]], top_n: int = 16) -> None:
    champ = sorted(
        ((n, rp[6]) for n, rp in probs.items() if rp[6] > 0.001),
        key=lambda x: -x[1],
    )
    print(f"\n  CHAMPIONSHIP WIN PROBABILITIES (top {top_n})")
    print(f"  {'─'*46}")
    for name, p in champ[:top_n]:
        bar = "█" * int(p * 50)
        print(f"  {name:<24}  {bar:<28}  {p:.1%}")
    print()


def print_ev_table(
    probs:   dict[str, list[float]],
    scoring: str = "standard",
    top_n:   int = 20,
) -> None:
    # Need seed per team for seed_bonus mode
    seed_map = {t.name: t.seed for t in build_bracket()}

    rows = []
    for name, rp in probs.items():
        seed = seed_map.get(name, 1)
        evs   = [rp[r] * get_points(r, seed, scoring) for r in range(1, 7)]
        total = sum(evs)
        rows.append((name, evs, total))
    rows.sort(key=lambda x: -x[2])

    hdr = f"  {'Team':<24}  {'R1':>6} {'R2':>6} {'R3':>6} {'R4':>6} {'R5':>6} {'R6':>6}  {'TOTAL':>7}"
    sep = "  " + "─" * (len(hdr) - 2)
    print(f"\n  TOP {top_n} TEAMS BY EXPECTED SCORE CONTRIBUTION  [{scoring}]")
    print(sep)
    print(hdr)
    print(sep)
    for name, evs, total in rows[:top_n]:
        print(
            f"  {name:<24}  {evs[0]:6.2f} {evs[1]:6.2f} {evs[2]:6.2f} "
            f"{evs[3]:6.2f} {evs[4]:6.2f} {evs[5]:6.2f}  {total:7.2f}"
        )
    print(sep)


# ── ESPN Pick Percentages ─────────────────────────────────────────────────────

def _fetch_espn_pick_pcts(bracket: list[Team]) -> dict[str, dict[str, float]]:
    """
    Fetch pick percentages for all 6 rounds from the ESPN Tournament Challenge
    Gambit API.  Returns {round_str: {team_name: fraction}} where round_str is
    "1" through "6" (string keys for JSON compatibility).

    For each round R, the fraction is the share of all submitted brackets that
    picked that team to WIN round R (i.e. advance past it).  Data comes from
    ~10M real public brackets.

    Rounds 2–6 have multiple teams per proposition (all teams that could
    potentially reach that matchup slot).  We store every team's percentage
    as-is; the opponent generator normalises the two actual competitors.
    """
    # Explicit aliases: ESPN name/abbrev → our team name.
    # Handles (a) name formatting differences, (b) play-in TBD slots.
    _ALIASES: dict[str, str] = {
        "st john's":          "St. John's",
        "saint john's":       "St. John's",
        "ca baptist":         "Cal Baptist",
        "cal baptist":        "Cal Baptist",
        "n dakota st":        "North Dakota St",
        "north dakota st":    "North Dakota St",
        "north dakota state": "North Dakota St",
        "tennessee st":       "Tennessee State",
        "tennessee state":    "Tennessee State",
        # Play-in TBD slots → hardcoded play-in winners
        "pv/leh":             "Lehigh",
        "prairie view":       "Lehigh",
        "tex/ncsu":           "NC State",
        "nc state":           "NC State",
        "how/umbc":           "UMBC",
        "howard":             "UMBC",
        # Abbreviation aliases
        "sju":  "St. John's",
        "cbu":  "Cal Baptist",
        "ndsu": "North Dakota St",
        "tnst": "Tennessee State",
        "ncsu": "NC State",
    }

    bracket_names = {t.name.lower(): t.name for t in bracket}

    def _match(espn_name: str, espn_abbrev: str) -> str | None:
        nl = espn_name.lower().strip()
        al = espn_abbrev.lower().strip()
        if nl in _ALIASES:
            return _ALIASES[nl]
        if al in _ALIASES:
            return _ALIASES[al]
        if nl in bracket_names:
            return bracket_names[nl]
        # Prefer longest substring match (avoids "Tennessee" eating "Tennessee State")
        best, best_len = None, 0
        for bkey, bname in bracket_names.items():
            if bkey in nl or nl in bkey:
                if len(bkey) > best_len:
                    best, best_len = bname, len(bkey)
        if best:
            return best
        for bkey, bname in bracket_names.items():
            if al and (al in bkey or bkey in al):
                return bname
        return None

    result: dict[str, dict[str, float]] = {}

    for rnd in range(1, 7):
        url = f"{ESPN_GAMBIT_URL}?scoringPeriodId={rnd}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read())
        except Exception as e:
            print(f"  [picks] ESPN API call failed for round {rnd} ({e}).")
            continue

        rnd_data: dict[str, float] = {}
        for prop in data.get("propositions", []):
            if prop.get("scoringPeriodId") != rnd:
                continue
            for outcome in prop.get("possibleOutcomes", []):
                counters = outcome.get("choiceCounters", [])
                if not counters:
                    continue
                pct = counters[0].get("percentage")
                if pct is None:
                    continue
                matched = _match(outcome.get("name", ""), outcome.get("abbrev", ""))
                if matched and matched not in rnd_data:
                    rnd_data[matched] = float(pct)

        n = len(rnd_data)
        if n:
            result[str(rnd)] = rnd_data
            print(f"  [picks]   Round {rnd}: {n} teams matched.")

    return result


def load_pick_pcts(
    bracket: list[Team],
    refresh: bool = False,
) -> dict[str, dict[str, float]]:
    """
    Load ESPN pick percentages for all 6 rounds from cache, or fetch fresh.
    Cache format: {"1": {team: pct}, "2": {team: pct}, ..., "6": {team: pct}}
    Use --refresh-picks to bypass the cache.
    """
    if not refresh and PICK_PCTS_CACHE_FILE.exists():
        data = json.loads(PICK_PCTS_CACHE_FILE.read_text())
        # Detect old single-round flat format and force refresh
        if data and not isinstance(next(iter(data.values())), dict):
            print("  [picks] Cache is old format — refreshing...")
        else:
            rounds = sorted(data.keys())
            print(f"  [picks] Loaded pick %s from cache ({PICK_PCTS_CACHE_FILE.name}, "
                  f"rounds {', '.join(rounds)}).")
            return data

    print("  [picks] Fetching pick percentages from ESPN Tournament Challenge (all 6 rounds)...")
    data = _fetch_espn_pick_pcts(bracket)
    if data:
        PICK_PCTS_CACHE_FILE.write_text(json.dumps(data, indent=2))
        print(f"  [picks] Saved to {PICK_PCTS_CACHE_FILE.name}.")
    else:
        print("  [picks] No data fetched — falling back to EV-weighted opponent generation.")
    return data


# ── Pool Optimizer ────────────────────────────────────────────────────────────
#
# Maximizes P(you finish 1st in your pool) via simulated annealing.
#
# Usage:
#   python bracket_optimizer.py --mode pool
#   python bracket_optimizer.py --mode pool --opponents 4
#   python bracket_optimizer.py --mode pool --save-opponents   # saves generated brackets
#
# To supply actual opponent brackets, create opponent_brackets.json:
#   [
#     {"name": "Alice", "choices": [0,1,0,1,...]},   <- 63 binary values
#     {"name": "Bob",   "choices": [1,0,1,0,...]}
#   ]
# choices[i]=0 → left team wins game i, choices[i]=1 → right team wins.
# Game order: R1 slots 0-31, R2 slots 32-47, R3 48-55, R4 56-59, R5 60-61, R6 62.
# Run with --mode ev first to see teams at each slot, or use --save-opponents to
# get a template.

POOL_N_SIMS   = 200_000
POOL_SA_ITERS = 5_000
POOL_NOISE    = 0.35      # fraction of opponent picks that are randomized

OPPONENT_FILE = Path(__file__).parent / "opponent_brackets.json"


def _game_round(slot: int) -> int:
    """Round number 1-6 for game slot index 0-62."""
    if slot < 32: return 1
    if slot < 48: return 2
    if slot < 56: return 3
    if slot < 60: return 4
    if slot < 62: return 5
    return 6


_ROUND_START = {1: 0, 2: 32, 3: 48, 4: 56, 5: 60, 6: 62}


def _downstream_slots(slot: int) -> list[int]:
    """
    Return the list of game slots downstream (later rounds) of `slot`,
    in round order.  E.g. R1 slot 0 → [32, 48, 56, 60, 62].
    """
    rnd = _game_round(slot)
    pos = slot - _ROUND_START[rnd]
    result = []
    for next_rnd in range(rnd + 1, 7):
        pos //= 2
        result.append(_ROUND_START[next_rnd] + pos)
    return result


def choices_to_winners(choices: list[int], bracket: list[Team]) -> list[Team]:
    """
    63 binary choices (0=left wins, 1=right wins) → 63 winning teams.
    At each game node, left/right refer to which of the two contestants
    advances from the lower half of the bracket tree.
    Flipping any single choice requires no cascading — making this ideal for SA.
    """
    current, winners, idx = list(bracket), [], 0
    while len(current) > 1:
        nxt = []
        for i in range(0, len(current), 2):
            w = current[i + choices[idx]]
            winners.append(w)
            nxt.append(w)
            idx += 1
        current = nxt
    return winners


def picks_to_choices(picks: dict, bracket: list[Team]) -> list[int]:
    """Convert picks dict {round: [(a,b,winner),...]} → 63 binary choices."""
    choices, current = [], list(bracket)
    for rnd in range(1, 7):
        nxt = []
        for i, (a, b, winner) in enumerate(picks[rnd]):
            choices.append(0 if winner.name == current[i * 2].name else 1)
            nxt.append(winner)
        current = nxt
    return choices


def winners_to_picks(winners: list[Team], bracket: list[Team]) -> dict:
    """Convert 63 winners list → picks dict."""
    picks, current, slot = {}, list(bracket), 0
    for rnd in range(1, 7):
        nxt, picks[rnd] = [], []
        for i in range(0, len(current), 2):
            a, b, w = current[i], current[i + 1], winners[slot]
            picks[rnd].append((a, b, w))
            nxt.append(w)
            slot += 1
        current = nxt
    return picks


def _encode_outcomes(
    bracket: list[Team],
    odds_cache: dict,
    n: int,
    t2i: dict[str, int],
):
    """
    Simulate n tournaments and return int array of shape (n, 63).
    outcome[sim, slot] = team index of the winner of game slot in that simulation.
    """
    import numpy as np
    out = np.empty((n, 63), dtype=np.int16)
    for s in range(n):
        current, slot, rnd = list(bracket), 0, 1
        while len(current) > 1:
            nxt = []
            for i in range(0, len(current), 2):
                a, b = current[i], current[i + 1]
                p = r1_prob_for(a, b, odds_cache)[0] if rnd == 1 else model_win_prob(a, b)
                w = a if random.random() < p else b
                out[s, slot] = t2i[w.name]
                nxt.append(w)
                slot += 1
            current, rnd = nxt, rnd + 1
    return out


def _score_vec(
    choices: list[int],
    bracket: list[Team],
    outcomes,           # np.ndarray (n_sims, 63)
    scoring: str,
    t2i: dict[str, int],
):
    """
    Score a bracket (as choices) against all pre-computed outcomes.
    Returns float array of shape (n_sims,).
    EV formula per game slot: P(correct) × get_points(round, seed, scoring)
    — but here we compute actual 0/1 correctness per simulation, not expected value.
    """
    import numpy as np
    ws   = choices_to_winners(choices, bracket)
    idxs = np.array([t2i[w.name] for w in ws], dtype=np.int16)
    pts  = np.array(
        [get_points(_game_round(j), ws[j].seed, scoring) for j in range(63)],
        dtype=np.float32,
    )
    return (outcomes == idxs).astype(np.float32) @ pts   # (n_sims,)


def _coherent_neighbor(
    choices: list[int],
    bracket: list[Team],
    probs:   dict[str, list[float]],
    scoring: str,
) -> list[int]:
    """
    SA neighbor: flip a random game slot and re-derive all downstream picks
    EV-optimally given the new winner advancing.

    Without this, flipping a R1 pick (e.g. Florida→Lehigh) leaves downstream
    choices unchanged, which now mean "Lehigh wins R2, R3, …, Championship" —
    near-zero probability that collapses win_p to 0% on every move.
    With coherent re-derivation, flipping R1 to Lehigh instead produces:
    "Lehigh upsets Florida in R1, then EV-optimal picks from R2 onward."
    """
    nxt  = choices[:]
    slot = random.randint(0, 62)
    nxt[slot] ^= 1

    downstream = _downstream_slots(slot)
    if not downstream:
        return nxt

    # Compute all 63 winners under the partially-flipped choices.
    # We will update all_winners in-place as we re-derive each downstream slot.
    all_winners = choices_to_winners(nxt, bracket)

    for d_slot in downstream:               # processed earliest-round-first
        d_rnd        = _game_round(d_slot)
        d_pos        = d_slot - _ROUND_START[d_rnd]
        child_start  = _ROUND_START[d_rnd - 1]
        left_slot    = child_start + 2 * d_pos
        right_slot   = left_slot + 1

        team_left  = all_winners[left_slot]
        team_right = all_winners[right_slot]

        ev_l = probs[team_left.name][d_rnd]  * get_points(d_rnd, team_left.seed,  scoring)
        ev_r = probs[team_right.name][d_rnd] * get_points(d_rnd, team_right.seed, scoring)

        nxt[d_slot]          = 0 if ev_l >= ev_r else 1
        all_winners[d_slot]  = team_left if nxt[d_slot] == 0 else team_right

    return nxt


def _gen_opponent_choices(
    bracket:   list[Team],
    probs:     dict[str, list[float]],
    scoring:   str,
    pick_pcts: dict[str, dict[str, float]] | None = None,
) -> list[int]:
    """
    Generate one stochastic opponent bracket as 63 binary choices.

    When pick_pcts is provided (ESPN public data from ~10M real brackets):
      For each game in round R between teams A and B, the ESPN data gives the
      MARGINAL fraction of all brackets picking each team to WIN round R.
      We normalise the two competitors' marginal percentages to get the
      conditional probability: P(pick B | matchup is A vs B in round R).
      This accurately models the human population for every round.
      No extra noise is added — the real pick distribution already captures variance.

    Without pick_pcts: EV-weighted with POOL_NOISE fraction random flips.
    """
    choices, current, rnd = [], list(bracket), 1
    while len(current) > 1:
        nxt = []
        rnd_pcts = pick_pcts.get(str(rnd)) if pick_pcts else None
        for i in range(0, len(current), 2):
            a, b = current[i], current[i + 1]
            if rnd_pcts is not None:
                p_a = rnd_pcts.get(a.name)
                p_b = rnd_pcts.get(b.name)
                if p_a is not None and p_b is not None and (p_a + p_b) > 0:
                    # Normalise marginal %s to get conditional pick probability
                    p_right = p_b / (p_a + p_b)
                else:
                    # Unmatched team (rare) — fall back to EV
                    ev_a = probs[a.name][rnd] * get_points(rnd, a.seed, scoring)
                    ev_b = probs[b.name][rnd] * get_points(rnd, b.seed, scoring)
                    total = ev_a + ev_b
                    p_right = (ev_b / total) if total > 0 else 0.5
            else:
                ev_a = probs[a.name][rnd] * get_points(rnd, a.seed, scoring)
                ev_b = probs[b.name][rnd] * get_points(rnd, b.seed, scoring)
                total = ev_a + ev_b
                p_right = (ev_b / total) if total > 0 else 0.5
                if random.random() < POOL_NOISE:
                    p_right = random.random()
            c = 1 if random.random() < p_right else 0
            choices.append(c)
            nxt.append(current[i + c])
        current, rnd = nxt, rnd + 1
    return choices


def _load_opponents(
    bracket:   list[Team],
    probs:     dict[str, list[float]],
    scoring:   str,
    n:         int,
    pick_pcts: dict[str, dict[str, float]] | None = None,
) -> tuple[list[list[int]], list[str]]:
    """Load opponent brackets from file if present, otherwise generate them."""
    if OPPONENT_FILE.exists():
        data = json.loads(OPPONENT_FILE.read_text())
        loaded   = [d["choices"] for d in data[:n]]
        names    = [d.get("name", f"Player {i+1}") for i, d in enumerate(data[:n])]
        shortage = n - len(loaded)
        if shortage > 0:
            src = "ESPN pick %s" if pick_pcts else "EV-weighted"
            print(f"  [pool] Only {len(loaded)} in file — generating {shortage} more ({src}).")
            for k in range(shortage):
                loaded.append(_gen_opponent_choices(bracket, probs, scoring, pick_pcts))
                names.append(f"Player {len(loaded)}")
        print(f"  [pool] Loaded {n} opponent brackets from {OPPONENT_FILE.name}.")
        return loaded, names

    src = "ESPN pick %s" if pick_pcts else "EV-weighted"
    print(f"  [pool] {OPPONENT_FILE.name} not found — generating {n} opponents ({src}).")
    choices_list = [_gen_opponent_choices(bracket, probs, scoring, pick_pcts) for _ in range(n)]
    names        = [f"Player {i+1}" for i in range(n)]
    return choices_list, names


def pool_optimize(
    bracket:     list[Team],
    odds_cache:  dict,
    probs:       dict[str, list[float]],
    ev_picks:    dict,
    scoring:     str,
    n_opponents: int = 4,
    save_opp:    bool = False,
    pick_pcts:   dict[str, dict[str, float]] | None = None,
) -> tuple[dict, float, float, list[list[int]], list[str]]:
    """
    Simulated annealing to find the bracket maximizing P(winning the pool).

    Algorithm:
      1. Pre-simulate POOL_N_SIMS tournament outcomes.
      2. Pre-compute each opponent's score across all outcomes (O(63 × n_sims) each).
      3. SA loop: flip one game choice at a time, accept if P(win) improves
         or by Metropolis criterion. No cascading needed due to choices encoding.

    Returns (pool_picks, pool_win_prob, ev_win_prob, opponent_choices, opponent_names).
    """
    try:
        import numpy as np
    except ImportError:
        print("  [pool] numpy is required: pip install numpy")
        return ev_picks, 0.0, 0.0, [], []

    t2i = {t.name: i for i, t in enumerate(bracket)}

    print(f"  [pool] Simulating {POOL_N_SIMS:,} tournament outcomes...")
    outcomes = _encode_outcomes(bracket, odds_cache, POOL_N_SIMS, t2i)

    opp_choices, opp_names = _load_opponents(bracket, probs, scoring, n_opponents, pick_pcts)

    if save_opp:
        payload = [{"name": nm, "choices": ch} for nm, ch in zip(opp_names, opp_choices)]
        OPPONENT_FILE.write_text(json.dumps(payload, indent=2))
        print(f"  [pool] Opponent brackets saved to {OPPONENT_FILE.name}.")

    print(f"  [pool] Pre-computing opponent score vectors...")
    opp_score_matrix = np.column_stack([
        _score_vec(ch, bracket, outcomes, scoring, t2i) for ch in opp_choices
    ])                                              # (n_sims, n_opponents)
    max_opp = opp_score_matrix.max(axis=1)          # (n_sims,)

    def win_p(choices: list[int]) -> float:
        my_scores = _score_vec(choices, bracket, outcomes, scoring, t2i)
        return float((my_scores > max_opp).mean())

    # Simulated annealing — start from EV-optimal bracket
    cur      = picks_to_choices(ev_picks, bracket)
    cur_p    = win_p(cur)
    best, best_p = cur[:], cur_p
    ev_win_p = cur_p

    print(f"  [pool] EV bracket P(win pool) = {ev_win_p:.2%}")
    print(f"  [pool] Running {POOL_SA_ITERS} SA iterations...")

    T0, T1 = 0.02, 0.001
    for it in range(POOL_SA_ITERS):
        T     = T0 * (T1 / T0) ** (it / POOL_SA_ITERS)
        nxt   = _coherent_neighbor(cur, bracket, probs, scoring)
        nxt_p = win_p(nxt)
        delta = nxt_p - cur_p
        if delta > 0 or random.random() < math.exp(delta / T):
            cur, cur_p = nxt, nxt_p
            if cur_p > best_p:
                best, best_p = cur[:], cur_p
        if (it + 1) % 500 == 0:
            print(f"    iter {it+1:4d}  best={best_p:.2%}  cur={cur_p:.2%}  T={T:.4f}")

    pool_picks = winners_to_picks(choices_to_winners(best, bracket), bracket)
    return pool_picks, best_p, ev_win_p, opp_choices, opp_names


def print_pool_bracket(
    ev_picks:    dict,
    pool_picks:  dict,
    probs:       dict[str, list[float]],
    odds_cache:  dict,
    scoring:     str,
    pool_p:      float,
    ev_p:        float,
    opp_names:   list[str],
) -> None:
    w = 96
    print("\n" + "=" * w)
    print("   POOL-OPTIMAL BRACKET  (maximize P(finishing 1st))")
    print("=" * w)
    print(f"   Scoring      : {_scoring_label(scoring)}")
    print(f"   Opponents    : {', '.join(opp_names)}")
    print(f"   EV bracket   : P(win pool) = {ev_p:.2%}")
    print(f"   Pool bracket : P(win pool) = {pool_p:.2%}  (+{pool_p - ev_p:.2%})")
    print("=" * w)

    hdr = (
        f"  {'':1} {'PICK':<26} {'vs OPPONENT':<26} "
        f"{'SRC':>5}  {'H2H%':>6}  {'P(RND)':>7}  {'PTS':>5}  {'EV':>6}"
    )
    sep = "  " + "─" * (len(hdr) - 2)

    n_changed = 0
    for rnd in range(1, 7):
        print(f"\n  ── {ROUND_NAMES[rnd].upper()} ──")
        print(hdr)
        print(sep)
        for (ea, eb, ev_w), (pa, pb, pool_w) in zip(ev_picks[rnd], pool_picks[rnd]):
            changed  = ev_w.name != pool_w.name
            marker   = "★" if changed else " "
            loser    = pb if pool_w.name == pa.name else pa
            p        = probs[pool_w.name][rnd]
            pts      = get_points(rnd, pool_w.seed, scoring)
            ev_val   = p * pts
            if rnd == 1:
                h2h, src = r1_prob_for(pool_w, loser, odds_cache)
            else:
                h2h, src = model_win_prob(pool_w, loser), "model"
            region_tag = f"  [{pool_w.region}]" if rnd == 1 else ""
            print(
                f"  {marker} {str(pool_w):<26} vs {str(loser):<26} "
                f"{src:>5}  {h2h:>6.1%}  {p:>7.1%}  {pts:>5.0f}  {ev_val:>6.2f}"
                f"{region_tag}"
            )
            if changed:
                n_changed += 1
                p_ev  = probs[ev_w.name][rnd]
                pts_ev = get_points(rnd, ev_w.seed, scoring)
                print(
                    f"    └─ EV had: {str(ev_w):<26}             "
                    f"{'':>6}  {p_ev:>7.1%}  {pts_ev:>5.0f}  {p_ev*pts_ev:>6.2f}"
                )

    champion = pool_picks[6][0][2]
    print(f"\n{'═'*w}")
    print(f"  ★  CHAMPION: {champion}  (P={probs[champion.name][6]:.1%})")
    print(f"     {n_changed} picks differ from EV-optimal bracket")
    print(f"{'═'*w}\n")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)

    args           = sys.argv[1:]
    refresh        = "--refresh-odds" in args
    refresh_picks  = "--refresh-picks" in args

    # --scoring standard | seed
    scoring = "standard"
    if "--scoring" in args:
        idx = args.index("--scoring")
        val = args[idx + 1] if idx + 1 < len(args) else ""
        if val in ("seed", "seed_bonus"):
            scoring = "seed_bonus"
        elif val == "standard":
            scoring = "standard"
        else:
            print(f"Unknown scoring mode '{val}'. Use: standard | seed")
            sys.exit(1)

    # --mode ev (default) | pool
    mode = "ev"
    if "--mode" in args:
        idx = args.index("--mode")
        val = args[idx + 1] if idx + 1 < len(args) else ""
        if val in ("ev", "pool"):
            mode = val
        else:
            print(f"Unknown mode '{val}'. Use: ev | pool")
            sys.exit(1)

    # --opponents N  (default 4)
    n_opponents = 4
    if "--opponents" in args:
        idx = args.index("--opponents")
        n_opponents = int(args[idx + 1])

    save_opp = "--save-opponents" in args

    bracket = build_bracket()

    print(f"Loading Round 1 odds...  (scoring={scoring}, mode={mode})")
    odds_cache = load_r1_odds(bracket, refresh=refresh)
    n_cached   = len(odds_cache)

    print(f"Running {N_SIMULATIONS:,} simulations...")
    probs = simulate(bracket, odds_cache, N_SIMULATIONS)

    ev_picks, ev_score = optimize(bracket, probs, scoring)

    if mode == "pool":
        pick_pcts = load_pick_pcts(bracket, refresh=refresh_picks)
        pool_picks, pool_p, ev_p, opp_choices, opp_names = pool_optimize(
            bracket, odds_cache, probs, ev_picks, scoring, n_opponents, save_opp, pick_pcts,
        )
        print_pool_bracket(ev_picks, pool_picks, probs, odds_cache, scoring, pool_p, ev_p, opp_names)
        print_win_probs(probs)
    else:
        print_full_bracket(ev_picks, probs, ev_score, odds_cache, n_cached, scoring)
        print_win_probs(probs)
        print_ev_table(probs, scoring)
