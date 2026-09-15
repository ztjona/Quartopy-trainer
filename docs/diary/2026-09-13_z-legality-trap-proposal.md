# Z-series proposal — legality pair + depth-3 trap head

**Status: APPROVED 2026-09-14; implemented, pre-launch checks in progress
(see the §3 status column; run plan revised for 2 CPUs in §4).** AI-drafted in response to
`training_illegal.md` (interpretability-side recommendations) plus four new
measurements taken the same day on the champion `Yb_hotChamp(3)0612_HOT_1.0_seedB`
E_10000. The numbers come from direct measurement; the mechanism stories and
projections are inferential and are marked as such.

## TL;DR

One code version (**Z**) with two levers, both **off by default**. Each is a
single-factor change to the champion recipe, and every arm is seed-paired against
the existing Yb runs:

| lever | what | motivation |
|---|---|---|
| **L** (legality) | forfeit target: `Q(s, illegal a) → −1` on both heads | interp request: a champion whose 16 outputs all mean something (§2.1) |
| **T** (trap head) | aux BCE head on a **depth-3 place label**: "placing here leaves every give hot" | the forced floor is **86% depth-3 place-avoidable**, and the champion picks a trap cell **26%** of the time when it has a choice (§1.2) |

Because the trainer is **bit-deterministic per seed** (§1.4), the control arms
(L0T0) are the existing `Yb(2)` (seed 5) and `Yb(3)` (seed 7), including their
E_0000 twins and 50-epoch checkpoints. Only treatment arms cost compute.

## 1. New evidence (2026-09-13)

Probe scripts live in the session scratchpad (`illegal_top1_probe.py`,
`forced_headroom_probe.py`, `minimax_perspective_probe.py`). They should be
folded into `analysis/competence_audit/` as part of Z0 (§3).

### 1.1 Raw illegal top-1 on the champion

400 games vs uniform random, deterministic argmax:

| head | raw top-1 illegal | median Q(illegal top-1) − max Q(legal) |
|---|---|---|
| place | **69.9%** (1216/1739); 0% on an empty board, 4.5% with 1 piece, 78–100% (mostly ~90%) from 2 pieces on | +0.033 |
| select | **25.5%** (394/1546) | +0.010 |

The interp repo's Test F reports 67.2% / 28.5% on its own position set, which
agrees. The bot filters illegal moves (`Quarto_unified_bot._choose_*`), and every
training loss masks them: TD bootstraps via `_masked_max`, the oracle SmoothL1 uses
the legal mask, the hot BCE is multiplied by `legal`, and the place-win hinge uses
`legal*(1−win)`. Illegal slots therefore get **zero gradient**. Play and the
audit's Tests A–E are unaffected. Our Test D/D′ on Yb(3) records the same effect:
gap −0.356, input-driven.

**Why QC failed** (the interp memo asks this first): QC's BCE sat on a **sibling
head** (`fc_aux_legality`), and its bot fell back to the next valid rank. So the
Q-heads' illegal slots never received a gradient, and `invalid_argmax_rate` stayed
at its epoch-1 value (0.32 → 0.324). λ, tanh saturation and epoch count were not
the cause. Lever L supervises the Q-head slots themselves, so it doesn't share
this failure mode.

### 1.2 The forced floor is a depth-3 placement error

A cell is a **trap** if placing the in-hand piece there does not win and leaves
**every** remaining piece hot, so my next give is forced. Each agent loss is
classified by the agent's last placement before the fatal give:

| opponent (games) | loss | avoidable give | forced / **trap-avoidable** | forced / deep | forced / missed win | in-play **trap rate** |
|---|---|---|---|---|---|---|
| punishing, agent argmax (5000) | 8.84% | 0.74% | **6.94%** | 0.86% | 0.30% | **26.3%** (347/1320) |
| MinimaxBot d2, agent T=0.1 (600) | 58.3% | 17.5% | **34.3%** | 5.7% | 0.8% | **29.4%** (206/701) |
| MinimaxBot d2 random ties, agent argmax (300) | 49.3% | 6.0% | **33.7%** | 9.3% | 0.3% | **32.6%** (101/310) |
| MinimaxBot d2 random ties, agent T=0.1 (300) | 57.0% | 11.3% | **37.7%** | 7.7% | 0.3% | **37.3%** (113/303) |

- **86% of forced losses vs the punisher (347/405) had a safe cell at the preceding
  placement.** Only 0.86% of games were forced from further back. The residual loss
  is overwhelmingly one ply of placement lookahead that the champion lacks.
- The **trap rate (26%)** is the place-side twin of the pre-Y **hot-give rate
  (16–20%)**, which the hot head cut to 2%.
- **Against MinimaxBot(d2), trap placements are the dominant loss in every
  setting:** 34–38% of games, about 70% of all losses. The trap rate there is
  higher (33–37%) than against the punisher, because minimax reaches harder
  positions.
- **Most of the 17.5% avoidable-give rate was T=0.1 sampling.** With random
  tie-breaks and the deployed argmax policy, avoidable-give losses fall to 6.0%
  of games (hot-give 3.85% per decision, near Test-B's 2.0%), and the win rate
  vs MinimaxBot(d2) is **50.7%**. Sampling at T=0.1 costs ~8 pp (43.0%), which
  roughly doubles hot-give and missed-win. So the round-robin's 41.4% (T=0.1 for
  every bot, fair across bots) understates the deployed argmax policy. The rest
  of the 17.5% was the non-random first-valid-cell opponent.

Why the place head doesn't learn this from TD: the place TD target already encodes
it for the **taken** cell. A trap cell's target is `γ·max Q_select(s') ≈
0.99·(−0.990) ≈ −0.98`, and a safe cell's is ≈0. But the target is sparse (one cell
per state) and passes through a bootstrap. This is the same situation the select
head was in before the hot head: a dense signal existed on paper, and the trunk
didn't allocate for it [AI-REASONED; the parallel to the series-Y mechanism is
an inference].

### 1.3 MinimaxBot: one real bug, and one property of depth counting

Checked against a correct reference search that uses the same depth convention
(`minimax_reference_check.py`, 200 random positions per phase and depth):

- **The bug is on the place→select edge.** `bot/minimax_bot.py` treats every
  placement as the maximizer and every selection as the minimizer with no sign
  flip. In Quarto **the same player places and then selects**, so that edge is
  scored as if the two moves belonged to opponents.
  - **Place, depth 3:** picks a strictly worse cell than the correct search in
    18/200 positions. In 58/58 positions offering a trap/safe choice it scores
    the trap +101 against 0 for safe cells, and places into the trap. An
    immediate win scores +103, the same sign as a trap.
  - **Select, depth 4:** wrong in principle, but it rarely matters on random
    positions: 1/200 best-set differences and 0 strictly worse picks.
  - **Depth ≤2 in both phases, and select at depth 3, match the correct search
    in 200/200.**
- **Depth counting, not the bug:** select depth 3 ≡ depth 2 ≡ the depth-1 hot
  rule *for the correct search too* (200/200). Three plies from a give end on the
  opponent's give, which can never end the game. Depth 1 is all zeros because a
  depth-0 node doesn't check for wins (Ta(2)'s "collapses to zero").
- **No past training was corrupted.** Every oracle ever trained was
  select-phase at depth 1, 2 or 3; all match the reference. The same holds for D1,
  the oracle-target audit, both probes, and the round-robin `MinimaxBot
  (depth=2)` opponent. The bug would have hit the next planned step, a depth ≥3
  *place* oracle (queue #1a), which would have trained the place head *into*
  traps.

What this changes in the record: see §7.

### 1.4 The trainer is bit-deterministic per seed

`Ya_hotHead(4)` (6k run, June 10) and `Yb_hotChamp(2)` (10k run, June 12) share
recipe and seed 5. Their checkpoints are **bit-identical** at E_0000, E_0050,
E_0100, E_1000 and E_6000. LR is constant (`CosineAnnealingLR` with `eta_min =
LR_F = LR`), so trajectories don't depend on `EPOCHS`. Two consequences:

1. **Controls are free.** L0T0 = Yb(2)/Yb(3), provided the Z code with every new λ
   at 0 reproduces them bit-exactly. That's a 50-epoch regression check (Z0-e).
2. **Screen by truncation.** Launch screen arms at 10k and read E_6000 for the
   screen verdict. Stop failing arms; passing arms continue and *become* the
   promotion run. Ya→Yb spent 6k + 10k per promoted arm; this spends 10k.

Nothing under `trainRL.py`, `QuartoRL/`, `models/` or `bot/` has changed since
commit 4aa6d4c (the Yb code). `torch`/`quartopy` versions still need confirming
(Z0-e).

## 2. The levers

### 2.1 L — forfeit target on illegal slots (the memo's option A)

```
L_illegal = λ_illegal · Σ_{b,a : valid_mask[b,a]=0} SmoothL1(q_row(b)[a], −1)
                      / max(1, Σ (1 − valid_mask))
```

- `q_row` is `Q_place` on PLACE rows and `Q_select` on SELECT rows: only the
  row's own head, over both buffers, including `done` rows.
- `illegal_forfeit_aux_loss(policy_net, exp_batch, lambda_illegal)` goes next to
  `hot_head_aux_loss` and does its own forward. It must be a **strict no-op when
  λ = 0, with no forward pass**, because a dropout forward consumes torch RNG and
  would break bit-exact reuse of the L0 controls.
- **Stays masked:** `_masked_max` in the TD bootstrap, the oracle loss mask, the
  hot BCE mask, the place-win hinge. Before legality is learned, illegal Q is
  arbitrary and must not leak into legal targets.
- **Why −1:** the lowest legal targets are a hot give (−101/102 = −0.990) and a
  trap placement (≈ −0.98). A forfeit at −1 therefore sits strictly below every
  legal move, which is the correct ordering. Per-element normalization caps the
  term regardless of how many cells are illegal (up to 15 per late place row).
- **Forced positions:** where every legal move is a hot give or a trap, the
  margin is only ~0.01–0.02 in tanh space. Test F excludes them, as the memo
  says. No game outcome changes there.

### 2.2 T — depth-3 trap head

- **Label** (frozen at state visit, like `target_hot_piece`): on each PLACE row,
  for each legal cell c, `trap[c] = 1` iff placing the in-hand piece at c does not
  win, the remaining pool is non-empty, and every remaining piece is hot on the
  resulting board. Winning cells get 0. Emitted as `target_trap_cell` when
  `EMIT_TRAP_MASK` (λ_trap > 0), zeros otherwise.
- **Model:** `QuartoCNNAutoregUnifiedS4HotTrap(S4Hot)` adds `fc_trap:
  Linear(512, 16)` and a `trap_logits()` accessor. `forward()` is unchanged, so
  the head is a training-time scaffold exactly like `fc_hot`. Triplet:
  `unified_autoreg` × `S4HotTrap` × `Quarto_unified_bot`. `fc_trap` is built after
  every existing layer, so the shared-layer init equals S4Hot's at the same seed.
- **Loss:** `trap_head_aux_loss` = λ_trap · masked `BCEWithLogits` on PLACE rows ×
  legal cells, mirroring `hot_head_aux_loss`. It's logged as `loss_trap_values`.
- **Cost:** worst case 16 cells × 15 pieces × 15 empties of win checks per row.
  Use the bit-attribute engine from the probe, with an early exit as soon as a
  cell has a safe give. Budget: <10% epoch overhead, measured in Z0.
- **Interp contract (memo §1):** preserved. `fc_trap` is a sibling of `fc_hot` off
  `fc1`; nothing sits between `fc1` and the Q-heads; the hooks, dropout and tanh
  are unchanged. The checkpoint gains `fc_trap.*` keys, and the handoff yaml must
  name them.

### 2.3 Option B — "an illegal move loses the game" in self-play (considered)

This is the literal RL version: turn off the bot's legality filter and end the
game with R = −1 when the chosen move is illegal. **It has the same target as
L:** a terminal forfeit transition's TD target is r = −1 with no bootstrap. B
learns that target only for illegal moves actually played, and each one costs a
truncated game. L applies the same rule to every illegal move of every sampled
state without playing it. The problem is how often B would forfeit here
(`forfeit_rate_probe.py`: 200 champion self-play games, sampling as in training,
illegal Q set to −1 to simulate *perfectly learned* legality):

| sampling | games with a forfeit | P(illegal) per move at ≥8 pieces |
|---|---|---|
| T = 2 (training exploration) | **96.9%** | 52% |
| T = 0.1 (benchmark temperature) | **44.6%** | 15% |

- **At T = 2**, tanh caps Q to (−1, 1), so no action can be more than e ≈ 2.7×
  as likely as another. Learning cannot make illegal moves rare.
- **At T = 0.1**, in positions the network already believes lost, legal moves
  sit near −0.98 and a forfeit at −1 is barely worse. That's the correct value
  (losing now vs two plies later), so forfeit semantics add no pressure there.
- **The forfeits land in the late game**, which is where the oracle, hot-head
  and place-win supervision live (`N_LAST_STATES = 4`). B would reshape the
  training distribution, not just add legality, so it isn't a single-factor
  change for the controlled pair.
- **"No loss change" holds only for place.** Place forfeits flow through the
  existing TD loss once the invalid-action assertion in
  `DQN_training_step_decoupled_autoreg` is relaxed. Select is trained *only* on
  the oracle's legal-piece targets, so a select forfeit gives no gradient unless
  its −1 is written into that target vector. That is L's target, one slot at a
  time.
- **The engine doesn't forfeit.** Quartopy retries an invalid move up to 16
  times, so B also needs forfeit handling in the self-play loop.

**Workable variants:**

- **B1:** explore over legal moves as now, but forfeit whenever the network's
  *greedy* choice is illegal. It's realistic where it matters, since the
  deployed argmax must really be legal. The signal self-extinguishes once argmax
  is legal, so illegal Q ends just below the best legal value (ordering only,
  like the memo's option C). Early games from a random init will be short.
- **Forfeit-semantics evaluation (recommended regardless):** a bot flag
  `forfeit_on_illegal` plays the *unmasked argmax* and loses the game on an
  illegal choice. It's the realistic test of legality for any lever. Gate:
  zero forfeits outside positions that were already forced-lost. Sampled
  T = 0.1 play keeps the mask, because the −1 vs −0.98 near-tie makes sampled
  forfeits unavoidable under any lever.

### 2.4 Not in this iteration

- **Place-side minimax oracle (queue #1a):** blocked by §1.3. Even with the fix, a
  correct depth-3 place oracle carries the same win/trap/safe information as
  X(1) plus the T label. The BCE-head route is the one already proven by Y.
- **Deeper lookahead** (depth-5 place, depth-4/6 select, offensive zugzwang):
  targets the 0.86% deep residual and needs the negamax fix first. Revisit after Z.
- **Dropout factor (memo §3):** `QuartoCNNAutoregLowDropout` is the decoupled
  128-unit trunk in `models/CNN_autoreg.py`, not an S4Hot variant, so it would need
  a new class. Deferred to keep the 2 × 2 × 2-seed design within compute.
- **Closed axes:** `N_LAST_STATES` (W, Yc), λ_hot > 1 (Yb), stage-B hot wiring
  (Yb diagnostic).

## 3. Z0 — prerequisites (no training)

| # | item | why | status (2026-09-14) |
|---|---|---|---|
| a | **Test F** in `audit.py`: raw illegal top-1 per head, piece-count buckets 1–4 / 5–8 / 9–12 / 13–15, forced positions excluded (place: all legal cells are traps; select: all gives hot) + a `METRICS.md` row | gate for L; comparable to the interp repo's Test F | done (`run_tests_fg`; also in the live training audit) |
| b | **Test G** (static trap avoidance) in `audit.py`, and a `forced_trap_avoidable / forced_deep / forced_missed_win` split plus an in-play `trap_rate` in `loss_autopsy.py`; all built on `_trap_cells`, the training label's rule | gate for T | done |
| c | Baseline Test F/G and the new autopsy fields on Yb(2), Yb(3), Ya(4). Random-tie `MinimaxBot(d2)` opponent (`--opponent minimax2r`) and a 2000-game argmax baseline for Yb(3) | the reference rows; the 50.7% argmax figure rests on only 300 games | opponent done; baselines to run |
| d | **Fix MinimaxBot** (negamax: negate on the place→select edge only). Regression: depth ≤2 bit-identical on a fixed position set; depth-3 place avoids traps; matches a reference search | required before any depth ≥3 oracle or benchmark | done: depth 1–2 identical on 240 recorded positions; reference match 200/200 (select d3/d4, place d3); trap probe 58/58 → 0/58; `tests/test_minimax_bot.py` |
| e | **Bit-exact regression:** Z code with λ_illegal = λ_trap = 0 at seeds 5 and 7 must equal Yb(2)/Yb(3) at E_0050 and E_0100 (the latter covers one live audit with Tests F/G) | licenses reusing Yb as L0T0 | **done: E_0000/0050/0100 bit-identical for both seeds, with the live audit enabled.** Two latent bugs found and fixed on the way: the live audit had been silently disabled in every `run_trains.py`-generated script (path resolved from `train_scripts/`; Yb's logs say `live audit DISABLED`), and its JSONL write failed until the results folder existed. The audit's state sampler reseeds the RNG, so it now saves/restores torch/numpy/python RNG state, which is what keeps λ=0 identical to Yb |
| f | **Provenance:** `CHECKPOINTS/<exp>/<exp>.meta.json` at start (all config globals, seed, git commit + dirty flag, quartopy/torch versions, loss weights, legality-masking record) | memo §4; E_0000 and 50-epoch checkpoints are already saved | done |
| g | Fold the scratch probes into the suite | reproducibility | done for the gates (audit F/G, autopsy split/opponent/forfeit, reference search in tests) |
| h | `--forfeit-on-illegal` (unmasked argmax; an illegal choice loses) in `loss_autopsy.py` | realistic legality gate for any lever (§2.3) | done |

Unit tests: `tests/test_z_levers.py` (fast engine vs quartopy on 23,953
placements; trap label vs brute force on 498 states; forfeit loss is a strict
no-op at λ=0 and only touches illegal slots; S4HotTrap init equals S4Hot's;
generated labels match the stored states).

## 4. Runs

All arms use the Yb(3) recipe (`S4Hot`, depth-2 oracle always on, λ_hot = 1.0,
λ_place_win = 0.5, N = 4, 10k epochs). Parallel launch uses the standard
`run_trains.py` nohup block (configs in `run_trains.py` → Z-series).

**Revised 2026-09-14 for the reduced instance (2 vCPUs, 11 GB): two runs in
parallel, twice, as a nested design.** The legality lever goes in first; the
trap head is then added on top of it:

| step | arms (seed) | purpose | control |
|---|---|---|---|
| **pilot** | `Za_legal` λ_illegal ∈ {0.1, 1.0} (s7), launched at 10k | pick λ\* = smallest λ with live Test F < 1% on both heads by ~300 epochs, with live Test A/B tracking Yb(3) at the same epochs. The other arm is stopped | Yb(3) live audit |
| **batch 1** | `Za_legal` λ\* (s7, the kept pilot arm) + `Zb_trap` λ\*, λ_trap = 1.0 (s7) | L1T0 and L1T1 at seed 7; E_6000 screen, E_10000 verdict. The first ~500 Zb epochs double as the trap-head debug (trap loss falling, live Test G moving, Test A holding) | Yb(3) |
| **batch 2** | `Za_legal` λ\* (s5) + `Zb_trap` (s5) | seed replicates | Yb(2) |

What 4 runs buy: the memo's controlled pair **L0T0 (Yb) vs L1T0** with 2 seeds,
the trap effect **L1T0 vs L1T1** with the same 2 seeds, and a legality-aware
champion candidate (L1T1). What they don't buy: λ_trap is set to 1.0 by the
Y-series precedent rather than bracketed, and there is no L0T1 cell (trap head
without legality). If the pilot or the batch-1 screen shows the legality term
costs competence, batch 2 switches to L0T1 so the trap result isn't built on a
damaged recipe.

**Compute:** in June, 10k epochs took ~54 h per run. With both cores free again
(`weak_search` stopped 2026-09-14), expect about the same per batch, so ~5 days
of machine time for both batches plus a few hours of pilot.

## 5. Gates (pre-registered; competence only)

Per the memo: **never select on interpretability outcomes.**

**L arms**, each against its seed-paired Yb:

| criterion | Yb(3) reference | pass |
|---|---|---|
| Test F raw illegal top-1, place / select (forced excluded, every bucket) | ~70% / ~25% | < 1% / < 1% |
| Test D Q(empty) − Q(occupied) | −0.356 | > 0 |
| forfeits in `forfeit_on_illegal` argmax games vs punisher (outside forced-lost positions) | ≈ 70% of place decisions would forfeit | 0 |
| Test-A / missed-win | 97.7% / 1.45% | ≥ 96.5% / ≤ 1.6% (Yb seed band) |
| hot-give / punishing avoidable | 2.0% / 0.95% | ≤ 3.4% / ≤ 1.0% |
| punishing forced | 8.19% | ≤ paired Yb + 1.0 pp |
| head-to-head vs paired Yb (2000 games) | — | ≥ 47% (±2.2 pp CI) |

Pick the **smallest λ_illegal that passes everything.**

**T arms:**

| criterion | Yb(3) reference | screen (E_6000) | crown (E_10000) |
|---|---|---|---|
| in-play trap rate vs punisher | 26.3% | ≤ 13% | ≤ 8% |
| punishing forced rate (20k games) | 8.19% | ≤ 6% | ≤ 5% |
| Test-A / missed-win / hot-give / avoidable | 97.7 / 1.45 / 2.0 / 0.95 | Yb seed band (≥ 96.5 / ≤ 1.6 / ≤ 3.4 / ≤ 1.0) | same |
| vs MinimaxBot(d2), round-robin protocol (T=0.1), 2000 games | 41.4% | — | ≥ 45% |
| vs random-tie MinimaxBot(d2), argmax, 2000 games | 50.7% (300 games; re-baseline in Z0-c) | — | > baseline + 2.2 pp |
| head-to-head vs Yb(3), 2000 games | — | — | ≥ 52.2% (CI excludes 50%) |

[AI-REASONED projection, not a gate: if the trap rate falls like hot-give did
(~75%), trap-avoidable forced losses go ~6.9% → ~1.7%. That is an upper bound,
because a dodged trap can still lose later.]

**Champion:** the best T arm that crowns. If its L1 twin also passes the L table
and sits within the seed band on every T gate, prefer the L1T1 arm: it matches
in competence and also knows legality.

## 6. Handoff to the interpretability repo

Unchanged from memo §6. In the yaml, name the only departures from memo §1:
`fc_trap.*` (T arms) and the forfeit target (L arms). Untrained twins: L arms
share the seed's Yb E_0000 bit-for-bit; T arms share it on every layer except
`fc_trap`.

## 7. Corrections to the record (pending approval)

1. **series-X / forward-queue #2:** "X(2) DEPTH_3 dominated". Depth-3 select
   targets equal depth-2 *by construction* (depth counting, not the bug; §1.3), so
   X(2) was a replicate of the baseline and its −0.22 pp is replicate noise. The
   "deeper planning is unmotivated" rationale for dropping #2 doesn't hold.
2. **Research-status open problem:** "deeper select oracle (Ta depth-1→2→4)".
   Depth 4 was never run (Tb_depth4 was dropped). Under the current bot it would
   differ from a correct search only rarely; place-side depth ≥3 is where the bug
   bites.
3. **METRICS.md depth note:** D1's "depth-2 minimax, a different, stronger
   notion". At depth 2 the oracle's partition *is* the depth-1 hot rule.
4. **series-Y hot-head diagnostic, reading #2:** "select adds depth-2 ranking
   structure among safe pieces". The oracle ties every safe piece at 0, so the
   26–34% select↔hot disagreement is unsupervised tie-breaking.
5. **Benchmarks:** before the 2026-09-14 fix (Z0-d), `MinimaxBot(depth ≥3)`
   placed *worse* than depth 2. Any depth ≥3 MinimaxBot result from before that
   date is invalid; depth ≤2 results are unaffected.

## 8. Where this departs from `training_illegal.md`

- The reference numbers are this repo's instruments: Test-A 97.7%, hot-give 2.0%,
  Test D −0.356, and 41.4% vs MinimaxBot(d2) from the round-robin (T=0.1). The
  argmax champion scores 50.7% against a random-tie MinimaxBot(d2). The memo's
  44.5% comes from a different protocol.
- L0 is **reused, not retrained** (§1.4). The memo's "same init per seed" holds
  bit-for-bit.
- The QC question is answered structurally (§1.1).
- The legality pair is embedded in a 2 × 2 with the trap lever, so the new
  competence champion comes with its own legality twin.
- The dropout factor is deferred, and the named class doesn't fit S4Hot (§2.4).
- The memo's option B (forfeit in self-play) is analysed and set aside for the
  pair; its realistic part is kept as a forfeit-semantics evaluation (§2.3).
