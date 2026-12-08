# 🎱 lotto-tracker

Live at **https://hlash99.github.io/lotto-tracker/**

Auto-updating Powerball + SuperLotto Plus tracker with server-side analysis.
GitHub Actions refreshes twice daily (10pm PT & 6am PT — after each game's
draw nights), commits fresh data, and GitHub Pages serves the result.

## What it tracks

- **Powerball** — full official history (NY Open Data) *plus drawn order*
  (Texas Lottery feed, which preserves the sequence the balls came out;
  verified against 650 OCR reads of the broadcast bar, 100% agreement).
- **SuperLotto Plus** — CA Lottery API. The API only exposes ~12 months, so
  `data/superlotto_results.csv` accumulates history across runs. CA publishes
  numbers sorted; drawn order is not available from any official feed.

## Analysis (recomputed every refresh)

- Hot/cold frequency + chi-square goodness-of-fit vs uniform, per game.
- **Order-dependence permutation test** (Powerball): does ball *i* influence
  ball *i+1* within a draw? Order is shuffled within each draw 5,000× to build
  the null, so number frequencies and without-replacement effects cancel out.
- **Stacked-frame hot-pixel check** (`scripts/stacked_frame.py`, both games):
  the astrophotography dark-frame idea — stack every draw and look for balls
  that stick out. A ball counts as a hot (or dead) pixel only if it clears a
  family-wise bar (max |z| over 2,000 simulated fair histories) *and* is off
  in the same direction in both independent halves of history. Also reports a
  fixed-pattern test (do halves / odd-vs-even draws agree on which balls run
  hot?), the smallest bias detectable at the current depth, and a
  recommendation + tickets built only from confirmed pixels.
- **Crowd model** (`scripts/crowd.py`, both games): predicts the players, not
  the balls. California pays every tier pari-mutuel and publishes the winner
  count per tier for every draw (`scripts/fetch_ca_prizes.py` →
  `data/ca_prizes_<game>.csv`, accumulating because the API only reaches back
  ~12 months). Among tickets that matched the special ball, the mean number of
  white matches equals the summed share of tickets holding each drawn ball, so
  per-ball shares come from a ridge regression across draws (shrunk toward
  uniform, strength by leave-one-out); special-ball shares come from 3+-white
  winners with vs without the special. Gated like everything else: whites must
  forecast crowding walk-forward (p < 0.01 on ≥ 50 draws), specials by
  leave-one-draw-out with a label-permutation p. When a gate is open the
  recommended tickets are drawn from the least-crowded slice of screened
  random tickets — same odds of winning, larger expected prize.
- **Ticket value** (`scripts/ev.py`, both games): what each recommended ticket
  is worth per dollar in cash, after 37% federal tax (California doesn't tax
  lottery wins) and the expected jackpot split (Poisson, using the crowd
  model's co-winner estimate). Next jackpot and ticket sales are estimated
  from California's prize tables; cash ratio and California's share of
  national Powerball sales are assumptions at the top of the script. Flags a
  draw as a good one to play when its value beats 90% of the last 100 draws.
  Value only - it doesn't change the odds.
- **One recommended ticket set per game** (`scripts/consolidated.py`):
  confirmed hot/dead pixels are always applied; the cluster method's tickets
  are used only once its *out-of-sample* record (draws after the 2026-10-11
  tuning) beats chance at p < 0.01 over ≥ 100 draws, on an exact
  overlap-aware test (total white matches across the 5 tickets, with the
  null mean/variance computed from how many tickets share each ball).
  Otherwise: screened random tickets (crowd-aware once that gate opens), no
  white ball repeated across the five, with a distinct special ball each —
  ~20% chance of some prize per draw vs ~4% for the cluster tickets, which
  share most balls and one PB.
- Screened quick picks: uniform random tickets, re-drawn if they match
  over-played human patterns (all-birthday, arithmetic sequences, past
  jackpots). Doesn't change the odds — nothing can — only reduces expected
  jackpot splitting.
- **Cluster-method picks** (`scripts/cluster_picker.py`, a port of the owner's
  JMP `f5.jsl`): adjacent-position pair KDEs (num1·num2 … num4·num5 — the
  physically plausible pairs; non-adjacent pairs excluded) on recent
  drawn-order draws, points selected at normalized density ≥ 0.77, tickets
  ranked by summed log pair-density; PB from the most-recently-active 1D
  density cluster (separate chamber). Window (270) and density (0.77) chosen by
  forward selection over a window × density grid (weak, fading signal); a
  rolling backtest is published next to the picks —
  currently consistent with chance, and the page says so. Powerball only:
  the method requires drawn order, which CA does not publish for SuperLotto
  (CPRA records request is the open path).

## Mega Millions and Fantasy 5 (added Dec 2026)

Both come from California's prize tables (`fetch_ca_prizes.py`, game ids 15
and 10), so their history starts with the ~12 months the CA API exposes and
accumulates from there. Each gets a latest draw, hot/cold + chi-square,
five recommended tickets (screened random, no number repeated across the
set), ticket value and hit scoring in the ledger. Mega Millions also gets the
crowd model, gated the same way as the other games. Fantasy 5 has no special
ball and California doesn't count losing tickets, so the crowd model's
identities don't apply; its ticket value uses recent per-winner payouts
(which already reflect sharing) and counts match 2 as a free $1 ticket.

## Layout

```
scripts/   fetchers + analysis + update.py (CI entry point)
data/      accumulated CSVs (committed so history grows)
data.json  published snapshot consumed by index.html + the dashboard card
```

Local run: `pip install numpy certifi && python scripts/update.py`
