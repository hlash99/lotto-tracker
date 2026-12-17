#!/usr/bin/env python3
"""
Server-side refresh for the lotto tracker.

1. Fetches fresh official results (Powerball sorted + drawn order, SuperLotto).
2. Recomputes all analysis: frequency stats, chi-square vs uniform, the
   within-draw order-dependence permutation test, the stacked-frame
   hot-pixel check, the crowd model (which numbers other players hold,
   from California's per-tier winner counts), and screened quick picks.
3. Scores the previous run's picks against the draw they were made for
   (last_result + rolling ledger, via hit_check.py).
4. Writes data.json for index.html and the dashboard card.

Run from anywhere: paths resolve relative to the repo root.
"""

import json
import math
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
DATA = ROOT / "data"

sys.path.insert(0, str(SCRIPTS))
import picker  # noqa: E402
import order_dependence_test as odt  # noqa: E402
import cluster_picker as cp  # noqa: E402
import stacked_frame as sf  # noqa: E402
import consolidated as co  # noqa: E402
import hit_check  # noqa: E402
import crowd  # noqa: E402
import ev  # noqa: E402

ORDER_TEST_PERMS = 5000

# Cluster-method window + density, re-tuned 2026-10-11 on a full grid
# (58 windows 30-1400 x 52 densities 0.50-0.999, adjacent pairs). In-sample
# leaders are indistinguishable from max-of-3016 noise, so the pick comes from
# forward selection (before each draw, play whichever setting led so far):
# it settled on w=270 / d=0.77, with 6 draws hitting 3+ vs 2.2 expected over
# the last 418 draws (p~0.02 vs 300 null sims) but only p~0.16 over the most
# recent 268 — weak and fading, not a demonstrated edge. See data.json tuning.
CLUSTER_WINDOW = 270
CLUSTER_DENSITY = 0.77
CLUSTER_TUNING = {
    "tuned": "2026-10-11 (window x density grid, forward selection)",
    "tuned_through": "2026-10-11",   # draws after this are out-of-sample
    "forward_draws": 418, "forward_hits3_draws": 6,
    "forward_null_mean": 2.19, "forward_p": 0.023, "recent_p": 0.16,
    "verdict": "weak, fading signal; within multiple-testing chance range",
}


def run(script, *args):
    cmd = [sys.executable, str(SCRIPTS / script), *args]
    print(f"$ {' '.join(cmd[1:])}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def freq_block(draws, game):
    """Frequency + chi-square summary for one game."""
    n = len(draws)
    whites = Counter(w for _, ws, _ in draws for w in ws)
    specials = Counter(s for _, _, s in draws)

    def chi(counts, cats, obs):
        stat, df = picker.chi_square_uniform(counts, cats, obs)
        p = picker.chi_square_pvalue(stat, df)
        return {"stat": round(stat, 1), "df": df, "p": round(p, 4),
                "uniform": p > 0.05}

    return {
        "draws": n,
        "first_date": draws[0][0],
        "last_date": draws[-1][0],
        "white_hot": whites.most_common(10),
        "white_cold": whites.most_common()[:-11:-1],
        "special_hot": specials.most_common(5),
        "special_cold": specials.most_common()[:-6:-1],
        "chi2_white": chi(whites, game["white_max"], 5 * n),
        "chi2_special": chi(specials, game["special_max"], n),
    }


def picks_block(draws, game, n_tickets=5):
    past = {(frozenset(w), s) for _, w, s in draws}
    out = []
    for _ in range(n_tickets):
        whites, special = picker.make_ticket(game, past)
        out.append({"whites": whites, "special": special})
    return out


def order_test_block():
    x = odt.load(DATA / "drawn_order.csv", "current")
    import numpy as np
    rng = np.random.default_rng(0)
    observed = [fn(x) for _, fn, _ in odt.STATS]
    null = np.empty((ORDER_TEST_PERMS, len(odt.STATS)))
    for p in range(ORDER_TEST_PERMS):
        xp = odt.permute_within_rows(x, rng)
        for j, (_, fn, _) in enumerate(odt.STATS):
            null[p, j] = fn(xp)

    results = []
    for j, (name, _, sided) in enumerate(odt.STATS):
        obs, ns = observed[j], null[:, j]
        if sided == "two":
            centered = np.abs(ns - ns.mean())
            pv = (1 + np.sum(centered >= abs(obs - ns.mean()))) / (ORDER_TEST_PERMS + 1)
        else:
            pv = (1 + np.sum(ns >= obs)) / (ORDER_TEST_PERMS + 1)
        results.append({"name": name, "observed": round(obs, 4),
                        "null_mean": round(float(ns.mean()), 4),
                        "p": round(float(pv), 4)})
    significant = any(r["p"] < 0.05 / len(results) for r in results)
    return {"draws": int(len(x)), "perms": ORDER_TEST_PERMS,
            "results": results, "dependence_detected": significant}


def latest_block(game_key):
    """Most recent draw, with drawn order for Powerball."""
    if game_key == "powerball":
        import csv
        with open(DATA / "drawn_order.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        last = rows[-1]
        drawn = [int(last[f"d{i}"]) for i in range(1, 6)]
        return {"date": last["draw_date"], "whites": sorted(drawn),
                "drawn_order": drawn, "special": int(last["powerball"]),
                "power_play": last["power_play"]}
    import csv
    with open(DATA / "superlotto_results.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    last = rows[-1]
    return {"date": last["draw_date"],
            "whites": [int(last[f"n{i}"]) for i in range(1, 6)],
            "special": int(last["mega"])}


def cluster_block():
    """f5.jsl-style pairwise-KDE cluster picks + rolling walk-forward backtest.
       Powerball only: the method requires drawn order, which CA does not
       publish for SuperLotto."""
    game = dict(cp.GAMES["powerball"])
    game["csv"] = str(DATA / "drawn_order.csv")
    dates, whites, specials = cp.load(game)
    W = CLUSTER_WINDOW

    tix, pools = cp.suggest_whites(whites[-W:], CLUSTER_DENSITY, 3, 5)
    pred, active, members = cp.suggest_special(specials[-W:], game["special_max"])
    hist_sets = [frozenset(int(v) for v in w) for w in whites]
    tickets = []
    for s, combo in tix:
        best = max(len(hs & set(combo)) for hs in hist_sets)
        tickets.append({"whites": sorted(set(combo)), "positional": list(combo),
                        "score": round(s, 1), "best_past_overlap": best})

    records = []
    bt = cp.run_backtest(whites, specials, game, W, CLUSTER_DENSITY, 3, 5,
                         records=records)
    # Overlap-aware version of the scoreboard (z3 treats the 5 near-duplicate
    # tickets as independent and overstates significance).
    bt["exact"] = co.match_sum_test(records, whites, game["white_max"])
    bt["exact_special"] = co.special_test(records, specials, game["special_max"])
    raw = {"combos": [list(map(int, c)) for _, c in tix], "special": int(pred),
           "records": records, "whites": whites, "specials": specials,
           "dates": dates, "white_max": game["white_max"],
           "special_max": game["special_max"]}
    return raw, {
        "window": W,
        "density": CLUSTER_DENSITY,
        "window_dates": [dates[-W], dates[-1]],
        "pools": pools,
        "tickets": tickets,
        "special_pick": pred,
        "special_cluster": [members[0], members[-1]],
        "backtest": bt,
        "tuning": CLUSTER_TUNING,
    }


# Mega Millions and Fantasy 5 (added Dec 2026). Their history comes from
# California's prize tables (data/ca_prizes_<game>.csv, ~12 months from the
# API, accumulating), so they get the same picks, ledger and ticket value,
# and Mega Millions gets the crowd model; Fantasy 5 has no special ball, so
# the crowd model's identities don't apply to it.
EXTRA_GAMES = (("megamillions", "Mega Ball", 70, 24),
               ("fantasy5", None, 39, None))
EMPTY_FRAME = {"hot": [], "dead": [], "balls": []}


def plain_tickets(N, draws, n_tickets=5):
    """Screened random tickets, no number repeated across the set."""
    rng = picker.rng
    past = {frozenset(w) for _, w, _ in draws}
    for _ in range(5000):
        pool = list(range(1, N + 1))
        rng.shuffle(pool)
        tix = [sorted(pool[5 * i:5 * i + 5]) for i in range(n_tickets)]
        if all(not picker.is_popular_pattern(t, None, set()) and frozenset(t) not in past
               for t in tix):
            return [{"whites": t, "special": None} for t in tix]
    return [{"whites": t, "special": None} for t in tix]


def extra_block(key, special_label, N, S):
    blk = {"special_label": special_label, "white_max": N, "special_max": S,
           "odds": math.comb(N, 5) * (S or 1)}
    draws = hit_check.load_draws(key, DATA)
    if len(draws) < 10:
        return {**blk, "available": False, "draws": len(draws),
                "reason": "Collecting California results; the next refresh fills this in."}
    date, whites, sp = draws[-1]
    blk.update({"available": True,
                "latest": {"date": date, "whites": sorted(whites), "special": sp}})
    game = {"white_max": N, "special_max": S}
    if S:
        blk["stats"] = freq_block(draws, game)
    else:
        n = len(draws)
        wc = Counter(w for _, ws, _ in draws for w in ws)
        stat, df = picker.chi_square_uniform(wc, N, 5 * n)
        pv = picker.chi_square_pvalue(stat, df)
        blk["stats"] = {"draws": n, "first_date": draws[0][0], "last_date": date,
                        "white_hot": wc.most_common(10),
                        "white_cold": wc.most_common()[:-11:-1],
                        "chi2_white": {"stat": round(stat, 1), "df": df,
                                       "p": round(pv, 4), "uniform": pv > 0.05}}
    prize_csv = DATA / f"ca_prizes_{key}.csv"
    if S:
        blk["crowd"] = crowd.crowd_block(prize_csv, game)
        tickets, summary = crowd.build_tickets(game, draws, EMPTY_FRAME,
                                               EMPTY_FRAME, blk["crowd"])
        source = "crowd" if (summary["white_used"] or summary["special_used"]) else "screened"
        blk["recommended"] = {"source": source, "tickets": tickets, "crowd": summary}
        blk["recommended"]["value"] = ev.value_block(prize_csv, key, game, tickets)
    else:
        tickets = plain_tickets(N, draws)
        blk["recommended"] = {"source": "screened", "tickets": tickets}
        blk["recommended"]["value"] = ev.value_block_plain(prize_csv, key, game, tickets)
    return blk


def main():
    # Previous run's picks were made for the draw after its `latest`; keep
    # them so they can be scored once that draw is in (see hit_check.py).
    prev = hit_check.load_previous(ROOT / "data.json")

    run("fetch_official_results.py", "--out", str(DATA / "official_results.csv"))
    run("fetch_drawn_order.py", "--out", str(DATA / "drawn_order.csv"),
        "--official", str(DATA / "official_results.csv"))
    run("fetch_superlotto.py", "--out", str(DATA / "superlotto_results.csv"))
    try:    # prize tables feed the crowd model only; never block the refresh
        run("fetch_ca_prizes.py", "--out-dir", str(DATA))
    except subprocess.CalledProcessError as e:
        print(f"prize-table fetch failed ({e}); using what is on disk", flush=True)

    out = {"updated": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    game_draws = {}
    for key, csv_name, special_label in (
            ("powerball", "official_results.csv", "Powerball"),
            ("superlotto", "superlotto_results.csv", "Mega")):
        game = dict(picker.GAMES[key])
        game["csv"] = str(DATA / csv_name)
        draws = picker.load_draws(game)
        out[key] = {
            "special_label": special_label,
            "white_max": game["white_max"],
            "special_max": game["special_max"],
            "odds": picker.jackpot_odds(game),
            "latest": latest_block(key),
            "stats": freq_block(draws, game),
            "picks": picks_block(draws, game),
            "frame": sf.frame_block(draws, game, special_label),
            "crowd": crowd.crowd_block(DATA / f"ca_prizes_{key}.csv", game),
        }
        game_draws[key] = (game, draws)

    out["powerball"]["order_test"] = order_test_block()
    raw, out["powerball"]["cluster"] = cluster_block()
    out["powerball"]["recommended"] = co.consolidate(
        {"white_max": raw["white_max"], "special_max": raw["special_max"]},
        out["powerball"]["frame"], raw["combos"], raw["special"], raw["records"],
        raw["whites"], raw["specials"], raw["dates"], CLUSTER_TUNING["tuned_through"])
    sl = out["superlotto"]
    sl["recommended"] = {
        "source": "screened", "tickets": sl["frame"]["tickets"],
        "pixels": {"hot": sl["frame"]["white"]["hot"], "dead": sl["frame"]["white"]["dead"],
                   "hot_special": sl["frame"]["special"]["hot"],
                   "dead_special": sl["frame"]["special"]["dead"]},
        "compare": {"recommended": co.prize_profile(
            sl["frame"]["tickets"], sl["white_max"], sl["special_max"])},
    }
    out["superlotto"]["order_note"] = (
        "CA Lottery publishes SuperLotto numbers sorted; drawn order is not "
        "available from any official feed.")
    out["superlotto"]["cluster"] = {
        "available": False,
        "reason": ("Cluster method requires drawn order. CA conducts mechanical "
                   "draws but publishes sorted numbers only — no stream archive "
                   "or drawing videos exist. A CPRA records request for the "
                   "official draw sequence is the remaining path."),
    }

    # Crowd-aware set: same screened random tickets, but no white ball repeated
    # across the five, and - once the crowd model has proven itself out of
    # sample - drawn from the numbers fewest other players hold. Left alone if
    # the cluster gate ever opens (its tickets then take over the whites).
    for key in ("powerball", "superlotto"):
        g = out[key]
        rec = g["recommended"]
        if rec["source"] != "screened":
            continue
        game, draws = game_draws[key]
        tickets, summary = crowd.build_tickets(
            game, draws, g["frame"]["white"], g["frame"]["special"], g["crowd"])
        if len(tickets) < len(rec["tickets"]):
            continue
        rec["tickets"] = tickets
        rec["crowd"] = summary
        if summary["white_used"] or summary["special_used"]:
            rec["source"] = "crowd"
        rec["compare"]["recommended"] = co.prize_profile(
            tickets, g["white_max"], g["special_max"])

    # Ticket value: cash, after federal tax and jackpot splitting (ev.py).
    for key in ("powerball", "superlotto"):
        g = out[key]
        try:
            g["recommended"]["value"] = ev.value_block(
                DATA / f"ca_prizes_{key}.csv", key, game_draws[key][0],
                g["recommended"]["tickets"])
        except Exception as e:  # never block the refresh
            print(f"{key} value block failed: {e}", flush=True)

    for key, label, N, S in EXTRA_GAMES:
        try:
            out[key] = extra_block(key, label, N, S)
        except Exception as e:  # never block the refresh
            print(f"{key} block failed: {e}", flush=True)

    hit_check.attach_results(out, prev, DATA)

    # Publish and score only pre-draw forecasts. A research failure must not
    # block official results. The dashboard labels stale snapshots.
    try:
        import research
        research.refresh(DATA)
    except Exception as e:
        print(f"Research refresh failed: {e}", flush=True)

    try:
        import probability
        probability.refresh(DATA)
    except Exception as e:
        print(f"Probability scoring failed: {e}", flush=True)

    with open(ROOT / "data.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"Wrote data.json (updated {out['updated']})")


if __name__ == "__main__":
    main()
