#!/usr/bin/env python3
"""
Ticket value - what a ticket is worth on average, in cash, after federal
tax and after the chance of splitting the jackpot.

Nothing here changes the odds of winning. It answers two money questions:
  1. For the next draw, how much is each recommended ticket worth per dollar
     spent, compared with an average ticket? (Less-crowded tickets split less.)
  2. Is the next draw one of the better draws to play, by that measure,
     compared with the past year of draws?

Inputs all come from data/ca_prizes_<game>.csv (California's published prize
table per draw):
  - a5s on each row is the advertised jackpot for that draw.
  - California tickets per draw: holders of the special ball are ~1/S of all
    tickets, and every holder lands in exactly one of the 0s..5s tiers, so
    tickets ~= S * (c0s + c1s + ... + c5s).
  - Lower-tier prizes (pari-mutuel in California): median of recent draws.

Next draw's jackpot = the game's starting jackpot if California's table shows a
jackpot winner, otherwise (assuming it rolled over) last advertised +
the typical rollover increase per California ticket sold x last draw's
California tickets. Next draw's ticket count comes from a log-log fit of
tickets on jackpot size (bigger jackpots sell more).

Assumptions (edit here if they drift):
  CASH_RATIO     lump-sum cash as a share of the advertised annuity jackpot
  CA_SHARE       California's share of national Powerball sales (the
                 Powerball jackpot is split nationally; SuperLotto Plus is
                 California-only)
  FEDERAL_TAX    top federal bracket, applied to prizes of $600 or more.
                 California does not tax California Lottery winnings.
Expected jackpot share with K other winners ~ Poisson(lam):
  E[1/(1+K)] = (1 - e^-lam) / lam,  lam = tickets * crowd / jackpot odds.
"""

import math
from math import comb

import numpy as np

import crowd

FEDERAL_TAX = 0.37
TAX_FLOOR = 600
RECENT = 20          # draws used for lower-tier medians and increase rate
HISTORY = 100        # draws the "good draw" percentile compares against
TOP = 0.90           # flag when the next draw beats this share of history
GAME = {
    "powerball":  {"price": 2.0, "cash_ratio": 0.45, "ca_share": 0.12, "reset": 20e6},
    "superlotto": {"price": 1.0, "cash_ratio": 0.50, "ca_share": 1.0,  "reset": 7e6},
    "megamillions": {"price": 5.0, "cash_ratio": 0.45, "ca_share": 0.12, "reset": 50e6},
    "fantasy5":   {"price": 1.0, "cash_ratio": 1.0,  "ca_share": 1.0,  "reset": None},
}


def tier_probs(N, S):
    total = comb(N, 5)
    out = {}
    for k in range(6):
        pw = comb(5, k) * comb(N - 5, 5 - k) / total
        out[f"{k}s"] = pw / S
        out[f"{k}"] = pw * (S - 1) / S
    return out


def ca_tickets(d, S):
    return S * sum(d["c"][f"{k}s"] for k in range(6))


def _fit_sales(draws, S):
    """log(tickets) = a + b log(jackpot), over draws with a jackpot amount."""
    x, y = [], []
    for d in draws:
        j = d["a"]["5s"]
        if j and j > 0:
            x.append(math.log(j))
            y.append(math.log(max(ca_tickets(d, S), 1)))
    if len(x) < 10:
        return None
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


def _tickets_for(fit, jackpot):
    a, b = fit
    return math.exp(a + b * math.log(jackpot))


def _lower_tiers(draws):
    """Median prize per lower tier over the recent window."""
    med = {}
    for t in crowd.TIERS[1:]:
        vals = [d["a"][t] for d in draws[-RECENT:] if d["a"][t]]
        med[t] = float(np.median(vals)) if vals else 0.0
    return med


def _after_tax(x):
    return x * (1 - FEDERAL_TAX) if x >= TAX_FLOOR else x


def _value(probs, lower, jackpot_cash, tickets_nat, odds, crowd_ratio):
    """Expected after-tax cash per ticket."""
    v = sum(probs[t] * _after_tax(lower[t]) for t in lower)
    lam = tickets_nat * max(crowd_ratio, 0.05) / odds
    share = 1.0 if lam < 1e-12 else (1 - math.exp(-lam)) / lam
    return v + probs["5s"] * _after_tax(jackpot_cash) * share, share


def value_block(prize_csv, game_key, game, tickets):
    cfg = GAME[game_key]
    N, S = game["white_max"], game["special_max"]
    draws = crowd.load_prizes(prize_csv)
    if len(draws) < RECENT + 10:
        return {"available": False,
                "reason": f"Needs {RECENT + 10}+ California prize tables ({len(draws)} so far)."}
    probs = tier_probs(N, S)
    odds = comb(N, 5) * S
    fit = _fit_sales(draws, S)
    if fit is None:
        return {"available": False, "reason": "Not enough jackpot data yet."}

    # Rollover increase per California ticket, from recent rollovers.
    rates = []
    for prev, cur in zip(draws[:-1], draws[1:]):
        jp, jc = prev["a"]["5s"], cur["a"]["5s"]
        if jp and jc and jc > jp:
            rates.append((jc - jp) / max(ca_tickets(prev, S), 1))
    rate = float(np.median(rates[-RECENT:])) if rates else 0.0
    last = draws[-1]
    if last["c"]["5s"]:                  # won in California: the next draw starts over
        j_next = cfg["reset"]
    else:
        j_next = (last["a"]["5s"] or cfg["reset"]) + rate * ca_tickets(last, S)
    j_next = round(j_next / 1e6) * 1e6

    def scen(jackpot, lower, crowd_ratio=1.0):
        t_ca = _tickets_for(fit, jackpot)
        val, share = _value(probs, lower, jackpot * cfg["cash_ratio"],
                            t_ca / cfg["ca_share"], odds, crowd_ratio)
        return val / cfg["price"], share, t_ca / cfg["ca_share"]

    lower = _lower_tiers(draws)
    avg_per_dollar, avg_share, t_nat = scen(j_next, lower)

    per_ticket = []
    for t in tickets:
        c = t.get("crowd", 1.0)
        v, sh, _ = scen(j_next, lower, c)
        per_ticket.append({"per_dollar": round(v, 3), "share": round(sh, 4)})

    # How the next draw compares with past draws (average ticket, each draw's
    # own advertised jackpot and the lower-tier medians known before it).
    hist = []
    start = max(RECENT, len(draws) - HISTORY)
    for i in range(start, len(draws)):
        j = draws[i]["a"]["5s"]
        if j:
            hist.append(scen(j, _lower_tiers(draws[:i]))[0])
    pct = float(np.mean([h < avg_per_dollar for h in hist])) if hist else None

    return {
        "available": True,
        "jackpot_next": j_next,
        "cash_next": round(j_next * cfg["cash_ratio"]),
        "tickets_next": round(t_nat, -3),
        "avg_per_dollar": round(avg_per_dollar, 3),
        "avg_share": round(avg_share, 4),
        "tickets": per_ticket,
        "set_per_dollar": round(float(np.mean([p["per_dollar"] for p in per_ticket])), 3)
                          if per_ticket else None,
        "percentile": None if pct is None else round(pct, 3),
        "history_draws": len(hist),
        "good_draw": pct is not None and pct >= TOP,
        "price": cfg["price"],
        "assumptions": {"cash_ratio": cfg["cash_ratio"], "ca_share": cfg["ca_share"],
                        "federal_tax": FEDERAL_TAX, "tax_floor": TAX_FLOOR},
        "as_of": last["date"],
    }


# ------------------------------------------------- games with no special ball

def load_plain(prize_csv):
    """Fantasy 5 rows: whites, counts and amounts for tiers 5/4/3/2."""
    import csv
    from pathlib import Path
    out = []
    if not Path(prize_csv).exists():
        return out
    with open(prize_csv, newline="") as f:
        for r in csv.DictReader(f):
            try:
                c = {t: int(r[f"c{t}"]) for t in ("5", "4", "3", "2")}
            except (KeyError, ValueError, TypeError):
                continue
            a = {}
            for t in ("5", "4", "3", "2"):
                try:
                    a[t] = float(r[f"a{t}"])
                except (KeyError, ValueError, TypeError):
                    a[t] = None
            out.append({"date": r["draw_date"], "c": c, "a": a})
    out.sort(key=lambda d: d["date"])
    return out


def value_block_plain(prize_csv, game_key, game, tickets):
    """Fantasy 5: every tier pari-mutuel, top prize paid in cash, no special.
    The amount California paid per winner already reflects sharing, so the
    value uses recent per-winner medians directly. Match 2 = a free $1 ticket."""
    cfg = GAME[game_key]
    N = game["white_max"]
    draws = load_plain(prize_csv)
    if len(draws) < RECENT + 10:
        return {"available": False,
                "reason": f"Needs {RECENT + 10}+ California prize tables ({len(draws)} so far)."}
    total = comb(N, 5)
    probs = {str(k): comb(5, k) * comb(N - 5, 5 - k) / total for k in (5, 4, 3, 2)}

    def per_dollar(window):
        v = probs["2"] * cfg["price"]
        meds = {}
        for t in ("5", "4", "3"):
            vals = [d["a"][t] for d in window if d["a"][t] and d["c"][t] > 0]
            meds[t] = float(np.median(vals)) if vals else 0.0
            v += probs[t] * _after_tax(meds[t])
        return v / cfg["price"], meds

    now, meds = per_dollar(draws[-RECENT:])
    hist = [per_dollar(draws[i - RECENT:i])[0]
            for i in range(max(RECENT, len(draws) - HISTORY), len(draws))]
    pct = float(np.mean([h < now for h in hist])) if hist else None
    tix = float(np.median([d["c"]["2"] / probs["2"] for d in draws[-RECENT:]]))
    return {
        "available": True, "plain": True,
        "top_prize": round(meds["5"]), "tickets_next": round(tix, -3),
        "avg_per_dollar": round(now, 3), "set_per_dollar": round(now, 3),
        "tickets": [{"per_dollar": round(now, 3)} for _ in tickets],
        "percentile": None if pct is None else round(pct, 3),
        "history_draws": len(hist), "good_draw": pct is not None and pct >= TOP,
        "price": cfg["price"],
        "assumptions": {"federal_tax": FEDERAL_TAX, "tax_floor": TAX_FLOOR},
        "as_of": draws[-1]["date"],
    }
