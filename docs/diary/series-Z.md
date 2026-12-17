# Series Z — legality pair (lever L) + depth-3 trap head (lever T)

Parent: [`Research-status.md`](../../Research-status.md). Design + pre-registered
gates: [`2026-09-13_z-legality-trap-proposal.md`](2026-09-13_z-legality-trap-proposal.md).
Controls are the existing `Yb(2)` (seed 5) / `Yb(3)` (seed 7) runs, licensed by
the λ=0 bit-exact regression (Z0-e).

**Code change (new code letter).** Two levers, both strict no-ops at λ=0 (no
forward pass, no RNG draw — the determinism contract in `CLAUDE.md`):

- **L — `LAMBDA_ILLEGAL`**: `SmoothL1(Q(s, illegal a), −1)` on the row's own head
  (`Q_place` on PLACE rows, `Q_select` on SELECT rows), normalised by the batch's
  illegal-slot count. `illegal_forfeit_aux_loss` in `QuartoRL/RL_functions.py`,
  logged as `loss_data["loss_illegal_values"]`. Every other loss keeps its
  legal-only masking.
- **T — `LAMBDA_TRAP`**: masked `BCEWithLogits` on `QuartoCNNAutoregUnifiedS4HotTrap`'s
  `fc_trap` head against the frozen `target_trap_cell` label. Run as `Zb_trap`
  (L0T1) — **rejected 2026-10-03**, see below.

Also landed in Z0: `audit.py` Tests **F** (raw illegal top-1 per head) and **G**
(static trap avoidance), the autopsy's `forced_trap_avoidable / forced_deep /
forced_missed_win` split and in-play `trap_rate`, `--forfeit-on-illegal`, the
`MinimaxBot` place→select sign fix, and `<exp>.meta.json` provenance.

---

## Za_legal — does a forfeit target teach legality without costing competence?

**Hypothesis.** The champion's Q-heads never receive gradient on illegal slots
(every loss masks them), so its raw top-1 is illegal ~70% of the time on place and
~25% on select. Supervising those slots toward −1 — strictly below the lowest legal
target (a hot give at −0.990, a trap placement at ≈−0.98) — should make all 16
outputs of each head meaningful (the interpretability request) at no competence
cost, because it only fills in values the policy never consults.

**Fixed params.** Yb(3) recipe at seed 7: `unified_autoreg` × `S4Hot` ×
`Quarto_unified_bot`, `td_place_minimax_select` depth-2 oracle always on,
`LAMBDA_HOT=1.0`, `LAMBDA_PLACE_WIN=0.5`, `N_LAST_STATES=4`, `LAMBDA_TRAP=0`,
10000 epochs, `MAX_GRAD_NORM=1.0`, AdamW(lr 7e-4, amsgrad), constant LR.

| Arm | `LAMBDA_ILLEGAL` |
|---|---|
| Za(1) | 0.1 |
| Za(2) | 1.0 |

**Decision gate** (proposal §5): smallest λ passing *all* of Test F < 1% on both
heads, Test D > 0, zero forfeits under `--forfeit-on-illegal`, Test-A ≥ 96.5%,
missed-win ≤ 1.6%, hot-give ≤ 3.4%, punishing avoidable ≤ 1.0%, punishing forced
≤ Yb + 1.0 pp.

## Result — 2026-09-18 — **gate FAIL at both λ; lever rejected as specified**

**Headline.** The forfeit target does exactly what it was designed to do on the
**place** head and **nothing at all** on the **select** head, and it buys that
half-success with a large, λ-monotone competence regression that undoes most of
the Y-series gain. `Q_place`'s illegal slots go from *above* its legal slots to a
full unit below them; `Q_select`'s were already at the floor before the lever
existed, so there was nothing for the term to learn there.

### Headline table

All Test-A/B/F/G numbers on a **shared 2000-state set sampled from Yb(3)** (see
"Distribution control" below). Autopsy = `loss_autopsy.py --opponent punishing`,
10 000 games, argmax.

| metric | gate | **Yb(3)** (λ=0) | **Za(1)** λ=0.1 | **Za(2)** λ=1.0 |
|---|---|---|---|---|
| WR vs `bot_loss-BT` (final) | — | **95.1%** | 91.7% | 88.1% |
| WR vs `bot_random` (final) | — | **97.5%** | 95.4% | 93.5% |
| **Test F illegal top-1, PLACE** | < 1% | 81.7% | 1.5% ✗ | **0.35% ✓** |
| **Test F illegal top-1, SELECT** | < 1% | 28.3% | 25.4% ✗ | 27.1% ✗ |
| Test D `Q(empty) − Q(occupied)` | > 0 | −0.356 | **+0.457 ✓** | **+0.539 ✓** |
| forfeits / 4000 games — place | 0 | 3263 | — | **1** |
| forfeits / 4000 games — select | 0 | 722 | — | 3527 ✗ |
| Test A winning placement | ≥ 96.5% | **97.7%** | 85.0% ✗ | 81.6% ✗ |
| Test B hot-give rate | ≤ 3.4% | **2.01%** | 7.89% ✗ | 8.47% ✗ |
| punishing **avoidable** rate | ≤ 1.0% | **0.95%** | 5.15% ✗ | 6.67% ✗ |
| punishing **forced** rate | ≤ Yb + 1.0 pp | **8.22%** | 9.24% ✗ | 12.91% ✗ |
| punishing missed-win rate | ≤ 1.6% | **1.41%** | 9.16% ✗ | 14.72% ✗ |
| punishing loss rate | — | **9.17%** | 14.39% | 19.58% |
| in-play trap rate | (T gate) | 26.7% | 20.9% | 25.0% |

**No λ passes.** λ=1.0 clears the two legality gates it can clear (Test F place,
Test D) and fails everything else; λ=0.1 fails those too. Per §5 the lever is
**rejected as specified**.

### The forfeit test is the cleanest statement

`--forfeit-on-illegal` plays the *unmasked* argmax and loses the game on an
illegal choice — the realistic legality test.

| | place forfeits | select forfeits |
|---|---|---|
| Yb(3) | 3263 / 4000 games | 722 |
| Za(2) λ=1.0 | **1** | **3527** |

The place head is now essentially perfectly legal. The select head is untouched;
its forfeit count *rises* only because games survive the place phase and reach
more select decisions.

### Why the place side worked and the select side could not

`analysis/competence_audit/illegal_q_probe.py` (400 self-play matches at the
training temperature, per-slot Q split by `valid_mask`):

| head / slot class | Yb(3) | Za(1) λ=0.1 | Za(2) λ=1.0 |
|---|---|---|---|
| `Q_place` illegal, mean | **+0.251** | −0.766 | −0.955 |
| `Q_place` legal, mean | −0.143 | −0.199 | −0.339 |
| `Q_select` illegal, mean | **−0.873** | −0.871 | −0.898 |
| `Q_select` legal / safe (oracle 0), mean | −0.139 | −0.188 | **−0.363** |
| `Q_select` legal / hot (oracle −0.990), mean | −0.965 | −0.930 | −0.949 |

1. **On place the term had real work to do.** The baseline put illegal cells at
   **+0.251**, *above* its own legal cells — an error of ~1.25 against the −1
   target, with legal targets spanning the full tanh range (a winning cell ≈ +1,
   a trap ≈ −0.98). Dense, well-posed gradient; it converged.

2. **On select the term had no work to do.** The baseline already sat at
   **−0.873** on illegal pieces with *zero* supervision — error 0.13, the same
   order as the noise. The oracle's hot-give target is **−0.9902** and the forfeit
   is **−1.0**: a gap of 0.0098 in tanh output space, i.e. `atanh(−0.99) = −2.65`
   vs `atanh(−1) = −∞`. **The select head is asked to resolve a distinction its
   output layer cannot represent.** No λ fixes that; λ=1.0's illegal mean moved
   0.025.

3. **Test F select is a *tail* problem, and a mean loss can't see it.** The 28%
   is not "illegal slots are insufficiently negative on average" — it is the ~5%
   of illegal slots sitting near 0 (`Q_select` illegal p95 = −0.052, max +0.220 in
   Yb) beating a safe give that has drifted down. The `/ illegal.sum()` normaliser
   averages those offenders over ~21 000 slots per batch, so they receive almost
   no gradient. Place escaped this because *most* of its illegal slots were wrong.

4. **The cost is dynamic-range consumption, not gradient budget.** The weighted
   illegal term is tiny: 0.0069 of a 0.229 total loss at λ=0.1, 0.0130 of 0.294 at
   λ=1.0 (3–4%). But **every other objective got worse**, monotone in λ:

   | last-10% loss | Yb(3) | Za(1) | Za(2) |
   |---|---|---|---|
   | `loss_place` | 0.0740 | 0.1097 (+48%) | 0.1351 (+83%) |
   | `loss_select` | 0.0101 | 0.0174 (+72%) | 0.0268 (+165%) |
   | `loss_hot` (λ·BCE) | 0.0708 | 0.1168 (+65%) | 0.1385 (+96%) |
   | `loss_illegal` (λ·SmoothL1) | — | 0.0069 | 0.0130 |

   That is interference, not addition. Driving 16 bounded outputs to tanh
   saturation for a legality decision compresses the range left for ranking legal
   actions: Za(2)'s legal place slots run mean −0.339 / p95 +0.733 against Yb's
   −0.143 / +0.951. The **aux hot head itself** degrades on the shared state set
   (97.8% → 92.3% / 91.4%), so the damage is in the **shared trunk**, not in a
   head read-out.

### Distribution control

`audit.py` samples each net's own self-play states, and the weaker Za arms reach
more winnable positions (`n_winnable` 699 → 839 / 830), so the raw per-net audit
overstates the Test-A gap. Re-scoring all three nets on **one** state set sampled
from Yb(3) gives 97.71% → 84.98% / 81.55% — the same conclusion. Per-net audit
rows are in `competence_audit/results/<exp>/audit.jsonl`; the shared-set scoring is
`analysis/competence_audit/shared_state_audit.py` (folded in 2026-09-18 — it should
eventually become a `--states-from EXP` flag on `audit.py`).

### It is not a schedule you can wait out

Epoch at which the smoothed WR-vs-BT curve first crosses each level:

| level | Yb(3) | Za(1) λ=0.1 | Za(2) λ=1.0 |
|---|---|---|---|
| 0.80 | 990 | 1713 (1.7×) | 2064 (2.1×) |
| 0.85 | 1669 | 2886 (1.7×) | 4622 (2.8×) |
| 0.90 | 2421 | 5540 (2.3×) | never |
| 0.92 | 3049 | 8657 (2.8×) | never |
| 0.94 | 4241 | never | never |

The multiplier **grows** with the difficulty of the level, so the positive end-of-run
WR trends (+0.6 / +0.7 pp per 1000 ep) are not evidence that the arms would catch up.

### Gradient norm — not the story

Pre-clip `grad_norm_smoothed` last-10% mean / fraction of steps clipped
(`MAX_GRAD_NORM = 1.0`; the logged value is the norm **before** clipping, so
"> 1" simply means the clip fired):

| run | λ_hot | λ_ill | grad norm | clip rate | WR vs BT |
|---|---|---|---|---|---|
| Yb(1) | 0.3 | 0 | 1.37 | — | 94.2% |
| **Yb(3) champion** | 1.0 | 0 | **2.39** | **93.4%** | **95.1%** |
| Yb(4) | 2.0 | 0 | 5.43 | — | 94.3% |
| Za(1) | 1.0 | 0.1 | 2.83 | 99.3% | 91.7% |
| Za(2) | 1.0 | 1.0 | 2.98 | 99.9% | 88.1% |

**The champion already trains at ~2.4 with the clip firing on 93% of steps.** WR is
flat across a 4× span of grad norm (Yb(1)→Yb(4)). The optimizer is AdamW, whose
`m̂/(√v̂+ε)` update is invariant to a uniform rescale of the gradient — and a
global-norm clip *is* a uniform rescale — so the clip does not rotate or zero the
update; the residual effects are a mild re-weighting of high- vs low-gradient steps
inside the EMAs and a shifted balance against decoupled weight decay. Za's
+18–25% over the champion is a **loss-scale readout** of the extra aux term, not a
pathology. Confirms the standing rule: balance via λ, never by raising the clip.

### Process note

The proposal's pilot rule (§4) was to pick λ\* by ~300 epochs from the live audit
and stop the other arm. At epoch 300 the live audit already read λ=1.0 Test-F place
0.000 / Test-A 0.671 against λ=0.1's 0.121 / 0.658 — and both Test-A values were
already tracking well below Yb. Both arms nevertheless ran the full 10k, ≈108 h of
machine time for a verdict the instrument had by hour 3. **Enforce the stop rule.**

## Conclusion

1. **Lever L is rejected at both λ.** It fails the pre-registered gate on every
   competence row and on the select half of its own legality objective.
2. **A point target at −1 is the wrong shape.** It keeps pushing after the ordering
   is already correct (consuming tanh dynamic range that the value ranking needs),
   and averaged over all illegal slots it cannot see the tail that actually causes
   the Test-F failure.
3. **The select side needs a different target scale or no target at all.** With the
   oracle normalised by `(100 + depth)`, "hot" and "forfeit" are 0.0098 apart. Any
   select-side legality lever must either be scale-free (a hinge) or come with a
   re-normalised oracle.
4. **Za(1) is still a usable *interpretability* artifact** — Test D −0.356 → +0.457,
   Test F place 81.7% → 1.5%, at −3.4 pp WR. It cannot be the champion (the memo's
   own rule: never select on interpretability outcomes), but it is the legality-aware
   sibling the interp repo asked for, and it should be handed off as such.
5. **`Zb_trap` must run as L0T1** (`LAMBDA_ILLEGAL = 0`) — the proposal's own
   contingency (§4: "if the pilot or the batch-1 screen shows the legality term
   costs competence, batch 2 switches to L0T1"). The trap head is the lever aimed at
   the actual open problem; do not build it on a damaged recipe.

## Forward — what to run next

1. **`Zb_trap` on the clean Yb recipe** (`S4HotTrap`, `LAMBDA_TRAP=1.0`,
   `LAMBDA_ILLEGAL=0`, seeds 7 then 5, 10k with an E_6000 screen). No new code.
   Controls are Yb(3)/Yb(2), free. Gates unchanged from proposal §5 (T table).
2. **If legality is re-attempted, change its shape** — a per-row **hinge**
   (`relu(max_illegal Q − (max_legal Q − m))`, m ≈ 0.1) instead of the per-slot
   point target. Zero gradient once the ordering holds (no range consumption), and
   all gradient on the one offending slot (fixes the tail-invisibility). Optionally
   **place-only**: the select side gained nothing measurable and paid the largest
   share of the cost. Screen at 500–1000 epochs on the live audit, not 10k.
3. **A cheaper route to the same interp artifact:** fine-tune the Yb champion with
   the hinge lever for a few hundred epochs and watch Test A/B hold, rather than
   retraining 10k from scratch. (The `series-A.md` catastrophic-forgetting warning
   is about replay-buffer *distribution* shift; here the distribution is unchanged,
   so the risk is lower — but verify, don't assume.)

**[Superseded 2026-10-05]** item 1 ran as `Zb_trap` (below) and was rejected.

---

## Zb_trap — does a depth-3 trap head teach placement that avoids zugzwang?

**Hypothesis.** The forced floor (~8–9% of games vs the punisher, ~90% of the
champion's losses) is decided at the agent's *placement* one ply before the forced
give: in Yb(3), 1414 of its 1638 forced losses had a safe cell available at that
placement (`forced_trap_avoidable`). An aux BCE head that labels each cell as a
**trap** (placing there leaves every remaining piece hot) should do for placement
what the hot head did for the give: pressure the trunk to encode the depth-3
danger, so the place head stops walking into it.

**Fixed params.** Yb recipe run as **L0T1**, per the Za contingency:
`unified_autoreg` × `QuartoCNNAutoregUnifiedS4HotTrap` × `Quarto_unified_bot`,
depth-2 select oracle always on, `LAMBDA_HOT=1.0`, `LAMBDA_PLACE_WIN=0.5`,
`N_LAST_STATES=4`, **`LAMBDA_TRAP=1.0`**, `LAMBDA_ILLEGAL=0`, 10000 epochs. The
`fc_trap` head is a training-time scaffold, like `fc_hot`.

| Arm | seed | control |
|---|---|---|
| Zb(1) `Zb_trap(1)0930_TRAP_1.0_s7` | 7 | Yb(3) |
| Zb(2) `Zb_trap(2)0930_TRAP_1.0_s5` | 5 | Yb(2) |

**Decision gate** (proposal §5, T table): in-play trap rate ≤ 13% (E_6000) /
≤ 8% (crown); punishing forced ≤ 6% / ≤ 5%; Test-A ≥ 96.5%, missed-win ≤ 1.6%,
hot-give ≤ 3.4%, avoidable ≤ 1.0%; head-to-head vs Yb(3) ≥ 52.2%.

## Result — 2026-10-03 — **gate FAIL on both seeds; lever T rejected at λ=1.0**

**Headline.** The trap head moves the trap rate a little and the forced rate not at
all, and it pays for that with the select competence the Y-series bought. WR vs
`bot_loss-BT` (94.6 / 93.7% vs 95.1%) made the arms look "really close to champYb";
the punisher shows **~40% more losses** and the champion itself beats both seeds.

### Headline table

Autopsy = `loss_autopsy.py --opponent punishing`, **20 000 games**, argmax, all four
nets re-run 2026-10-03 with the Z split. Test A/B/F/G on a **shared 2000-state set
sampled from Yb(3)** (`shared_state_audit.py`). vs champYb = `tools/eval_vs_champion.py`,
both sides T=0.1, last 20 checkpoints pooled (4000 games).

| metric | gate (crown) | **Yb(3)** s7 | **Zb(1)** s7 | **Yb(2)** s5 | **Zb(2)** s5 |
|---|---|---|---|---|---|
| WR vs BT (final) | — | 95.1% | 94.6% | 95.1% | 93.7% |
| **WR vs champYb** | ≥ 52.2% | (50%, self) | 47.8% ✗ | 52.5% | 45.6% ✗ |
| punishing loss rate | — | **9.14%** | 13.10% | **9.99%** | 12.94% |
| in-play trap rate | ≤ 8% | 26.5% | 21.1% ✗ | 25.5% | 24.3% ✗ |
| **punishing forced** | ≤ 5% | 8.19% | 8.86% ✗ | 9.00% | 9.50% ✗ |
| — of which trap-avoidable | — | 1414 | 1446 | 1527 | 1586 |
| — deep (every cell a trap) | — | 158 | 196 | 175 | 187 |
| — missed win | — | 66 | 129 | 98 | 127 |
| punishing avoidable | ≤ 1.0% | 0.95% | 4.24% ✗ | 0.99% | 3.44% ✗ |
| punishing missed-win | ≤ 1.6% | 1.45% | 2.12% ✗ | 1.58% | 2.60% ✗ |
| Test A (shared) | ≥ 96.5% | 97.7% | 97.4% ✓ | 97.4% | 96.4% ✗ |
| **Test B hot-give (shared)** | ≤ 3.4% | 2.01% | 3.69% ✗ | 1.68% | 4.53% ✗ |
| Test B via aux hot head | — | 97.8% | 96.3% | 98.5% | 94.9% |
| Test G static trap rate (shared) | — | 30.1% | 25.1% | 30.7% | 24.7% |
| Test F illegal top-1 place / select | — | 81.7 / 28.3% | 68.8 / 25.4% | 76.7 / 26.4% | 71.7 / 22.8% |
| D1 `safe_piece_recall` | — | 0.976 | 0.930 | 0.962 | 0.952 |

**Every competence gate fails on both seeds** (Test A passes on s7 only). The
MinimaxBot crown games were not run; they could not change the verdict.

### The trap rate fell; the forced rate did not

The trap head does move what it targets: static Test G −5 to −6 pp on both seeds,
in-play −5.4 pp (s7) / −1.2 pp (s5). But the forced rate **rose** (+0.7 / +0.5 pp)
and the trap-avoidable forced losses rose with it (1414 → 1446, 1527 → 1586). Zb
reaches trap-decisive placements far more often (6862 vs 5344 per 20k games on s7),
so a lower rate over more exposures cancels out. The depth-3 label tells the net
"don't step here *now*"; it does not stop it steering into positions where the
choice keeps recurring. That is evidence the trap label is **too shallow** to be the
forced-floor lever, independent of the λ question below.

### The cost lands on select, through the shared trunk

Last-10% training losses (Yb(3) → Zb(1) / Zb(2)):

| term | Yb(3) | Zb(1) | Zb(2) |
|---|---|---|---|
| `loss_trap` | — | 0.272 | 0.278 |
| `loss_hot` | 0.071 | 0.100 (+41%) | 0.112 (+58%) |
| `loss_select` | 0.0101 | 0.0146 (+45%) | 0.0162 (+60%) |
| `loss_place` | 0.074 | 0.065 | 0.067 |
| total | 0.127 | 0.427 | 0.448 |

The trap head **never fits its label**: BCE 0.51 → ~0.27 by mid-run, then flat. Yet
it is ~64% of the total loss, so for the second half of training it dominates the
trunk gradient while learning nothing more. The place loss is untouched; the select
side (hot head, select head, hot-give, avoidable ×4) pays. **This is the Za pattern
again with a different aux term**: an extra objective on the shared trunk taxes the
select ranking first. Two consecutive Z levers now confirm that the select
competence Y bought is the most fragile thing in the recipe.

### Process note

The pre-registered screen did not fire because its instrument could not. The live
audit's Test G samples only **21–26** trap-decisive states (it read 0.50 at E_6000
on s7 and 0.52 on s5 — noise), and both arms again ran the full 10k (~54 h each).
The champion-rival curve (added 2026-10-03, below) would have separated them at
**E_3000**: 34.8% / 34.8% vs champYb against Yb's 43.3% / 44.8% (1800 games per
point). **Screen future arms on WR vs champYb plus live hot-give, and stop losers by
E_3000.**

### Side measurement — win geometry (interp Step 0)

`analysis/competence_audit/win_geometry.py` on Yb(3), 10k games per regime, at the
interp repo's request (they find champYb's `fc1` encodes diagonal threats less
cleanly, DAS-1 0.75 vs 0.98). Per group (4 rows / 4 cols / 2 diags / 9 squares):
diagonal win chances in T=2 self-play are **as frequent** as row/column ones (2.9%
vs 2.6–2.7% of decisions per group), so exposure is not the cause; and champYb
**takes them less** (pure-diagonal wins taken 82.1% vs 92–94% at T=0.1; 94.1% vs
98.3–98.6% vs the punisher) and loses on diagonals ~1.4× more per group (72 vs
41–54). Real, but small: closing it to row level would save ≈ 0.3 pp of punisher
loss rate. Recorded for the interp handoff, not a priority lever.

## Conclusion

1. **Lever T is rejected at λ=1.0.** It fails every competence gate on both seeds,
   and the champion beats both arms head-to-head (47.8 / 45.6%).
2. **The trap label is too shallow for the forced floor.** Fewer traps per decision
   did not mean fewer forced losses, because the policy reached more trap-decisive
   positions. A smaller λ would only shrink an effect that was already ≈0 on the
   gate metric.
3. **Aux heads on the shared trunk tax select first.** Za (point target) and Zb
   (BCE head) fail through the same channel: `loss_hot`/`loss_select` up 40–165%,
   hot-give ×2–4. Any further lever must be judged first on live hot-give.
4. **WR vs BT is saturated and no longer a useful screen.** From 2026-10-03
   `trainRL.py` also plays champYb every epoch (RNG-isolated, so λ=0 runs stay
   bit-identical to Yb — verified on/off for 12 epochs), and `compare_training.py`
   plots champYb + random instead of BT.
