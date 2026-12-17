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
    Mega Millions is different: every $5 ticket carries a 2x-10x multiplier and
    California's counts are prize shares (a 4x winner counts as 4), so they are
    divided by the average multiplier, 3. Check: in 109 draws California had 7
    match-5 wins; counts read as tickets imply 20, read as shares 7.1.
  - Lower-tier prizes are pari-mutuel in California: each tier's pool is split
    among its winners, so the pool is what gets estimated. Pool per ticket sold
    comes from recent draws, and a winner's expected prize is the next pool times
    the expected share. In Powerball and Mega Millions an unclaimed match-5 or
    match-4+special pool carries over until somebody in California wins it
    (Powerball's match-5 pool went from $0.06M to $3.7M and back in 2026), so
    there the next pool = what has piled up + one more draw's worth.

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
  FEDERAL_TAX    top federal bracket, applied to every prize: winnings are taxable
                 income at any size ($600 is only a reporting threshold).
                 California does not tax California Lottery winnings.
Expected jackpot share with K other winners ~ Poisson(lam):
  E[1/(1+K)] = (1 - e^-lam) / lam,  lam = tickets * crowd / jackpot odds.
"""

import math
from math import comb

import numpy as np

import crowd

FEDERAL_TAX = 0.37
TAX_FLOOR = 0
RECENT = 20          # draws used for lower-tier pools and increase rate
HISTORY = 100        # draws the "good draw" percentile compares against
TOP = 0.90           # flag when the next draw beats this share of history
GAME = {
    "powerball":  {"price": 2.0, "cash_ratio": 0.45, "ca_share": 0.12, "reset": 20e6, "carry": True},
    "superlotto": {"price": 1.0, "cash_ratio": 0.50, "ca_share": 1.0,  "reset": 7e6},
    "megamillions": {"price": 5.0, "cash_ratio": 0.45, "ca_share": 0.12, "reset": 50e6, "carry": True,
                     "shares": 3.0},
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


def ca_tickets(d, S, shares=1.0):
    """shares = average number of prize shares one ticket counts for."""
    return S * sum(d["c"][f"{k}s"] for k in range(6)) / shares


def _fit_sales(draws, S, shares=1.0):
    """log(tickets) = a + b log(jackpot), over draws with a jackpot amount."""
    x, y = [], []
    for d in draws:
        j = d["a"]["5s"]
        if j and j > 0:
            x.append(math.log(j))
            y.append(math.log(max(ca_tickets(d, S, shares), 1)))
    if len(x) < 10:
        return None
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


def _tickets_for(fit, jackpot):
    a, b = fit
    return math.exp(a + b * math.log(jackpot))


def _share(lam):
    """E[1/(1+K)] with K ~ Poisson(lam) other winners."""
    return 1.0 if lam < 1e-12 else (1 - math.exp(-lam)) / lam


def _lower_tiers(draws, S, probs, carry, tickets_next, shares=1.0):
    """Expected prize per lower tier for one winning ticket in the next draw,
    given `tickets_next` California tickets. Uses only the draws passed in."""
    out = {}
    sold = [ca_tickets(d, S, shares) for d in draws]
    for t in crowd.TIERS[1:]:
        amt = [d["a"][t] or 0.0 for d in draws]
        won = [d["c"][t] for d in draws]
        pool = None
        if carry and t in ("5", "4s"):
            hits = [i for i, c in enumerate(won) if c > 0]
            span = sum(sold[hits[0] + 1:hits[-1] + 1]) if hits else 0
            if len(hits) >= 2 and span:
                # everything paid in between, over every ticket sold in between
                rate = sum(amt[i] * won[i] for i in hits[1:]) / span
                carried = (amt[-1] if won[-1] == 0 and amt[-1] > 0   # Powerball prints the pool
                           else rate * sum(sold[hits[-1] + 1:]))
                pool = carried + rate * tickets_next
        if pool is None:
            n = sum(sold[-RECENT:])
            pool = (sum(a * max(c, 1) for a, c in zip(amt[-RECENT:], won[-RECENT:])) / n * tickets_next
                    if n else 0.0)
        out[t] = pool * _share(tickets_next * probs[t])
    return out


def _after_tax(x):
    return x * (1 - FEDERAL_TAX) if x >= TAX_FLOOR else x


def _value(probs, lower, jackpot_cash, tickets_nat, odds, crowd_ratio):
    """Expected after-tax cash per ticket."""
    v = sum(probs[t] * _after_tax(lower[t]) for t in lower)
    lam = tickets_nat * max(crowd_ratio, 0.05) / odds
    share = _share(lam)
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
    shares = cfg.get("shares", 1.0)
    fit = _fit_sales(draws, S, shares)
    if fit is None:
        return {"available": False, "reason": "Not enough jackpot data yet."}

    # Rollover increase per California ticket, from recent rollovers.
    rates = []
    for prev, cur in zip(draws[:-1], draws[1:]):
        jp, jc = prev["a"]["5s"], cur["a"]["5s"]
        if jp and jc and jc > jp:
            rates.append((jc - jp) / max(ca_tickets(prev, S, shares), 1))
    rate = float(np.median(rates[-RECENT:])) if rates else 0.0
    last = draws[-1]
    if last["c"]["5s"]:                  # won in California: the next draw starts over
        j_next = cfg["reset"]
    else:
        j_next = (last["a"]["5s"] or cfg["reset"]) + rate * ca_tickets(last, S, shares)
    j_next = round(j_next / 1e6) * 1e6

    def scen(jackpot, lower, crowd_ratio=1.0):
        t_ca = _tickets_for(fit, jackpot)
        val, share = _value(probs, lower, jackpot * cfg["cash_ratio"],
                            t_ca / cfg["ca_share"], odds, crowd_ratio)
        return val / cfg["price"], share, t_ca / cfg["ca_share"]

    tiers = lambda ds, jackpot: _lower_tiers(ds, S, probs, cfg.get("carry", False),
                                              _tickets_for(fit, jackpot), shares)
    lower = tiers(draws, j_next)
    avg_per_dollar, avg_share, t_nat = scen(j_next, lower)

    per_ticket = []
    for t in tickets:
        c = t.get("crowd", 1.0)
        v, sh, _ = scen(j_next, lower, c)
        per_ticket.append({"per_dollar": round(v, 3), "share": round(sh, 4)})

    # How the next draw compares with past draws (average ticket, each draw's
    # own advertised jackpot and the lower-tier pools known before it).
    hist = []
    start = max(RECENT, len(draws) - HISTORY)
    for i in range(start, len(draws)):
        j = draws[i]["a"]["5s"]
        if j:
            hist.append(scen(j, tiers(draws[:i], j))[0])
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
    A ticket's value is therefore what each tier paid out in total per ticket
    sold over the recent draws. Match 2 = a free $1 ticket."""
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
        sold = sum(d["c"]["2"] for d in window) / probs["2"]
        meds = {}
        for t in ("5", "4", "3"):
            vals = [d["a"][t] for d in window if d["a"][t] and d["c"][t] > 0]
            meds[t] = float(np.median(vals)) if vals else 0.0
            paid = sum((d["a"][t] or 0.0) * d["c"][t] for d in window)
            v += _after_tax(paid) / sold if sold else 0.0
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
