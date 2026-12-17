# Training a champion to probe champYb's diagonal weakness

Written 2026-10-01, on request, for the agent training the next Quarto
champion. Self-contained: it assumes the reader has not followed the
interpretability diary. Evidence:
[`../diary/2026-10-01_3B-causal-wave1c-geometry.md`](../diary/2026-10-01_3B-causal-wave1c-geometry.md).

## 1. What we found, in plain terms

We ask the current champion, **champYb**, a causal question: if we copy the
internal signal for "this piece completes a threat on group G" into a board
where that is false, does the network play the winning cell? We measure this
at the 512-unit `fc1` layer, using the best single direction the network
itself offers (**DAS-1**: a direction *trained* to do this, using no
interpretability dictionary). It succeeds, after correcting for chance, on:

| threatened group | DAS-1 success (median, 1 = perfect) |
|---|---:|
| rows, columns | 0.98 |
| 2×2 squares | 0.98 |
| **the two diagonals** | **0.75** (worst concept 0.50) |

So champYb represents **diagonal** threats less cleanly than any other kind of
line. It is a property of the network, not of our tools: the dictionary-based
methods we use downstream are worse still on diagonals (≈ 0), but DAS-1 needs
no dictionary. Replicated on two independent position sets.

Things that were **not** found, which matter for design: no row-vs-column
difference, no main-vs-anti-diagonal difference, and no edge-vs-centre line
difference once each concept is compared with its symmetric twin. The contrast
is between *kinds* of group (diagonal vs the rest), not positions on the board.

## 2. Why this might happen — the hypothesis to test

champYb's trunk: board one-hot plus 2 aux channels (18 in) → `conv1` 16 ch,
3×3, padding 1 → `conv2` 32 ch, 3×3, padding 1 → flatten (512) → `fc1` 512 →
two linear heads (`fc2_place`, `fc2_select`, 16 each, tanh). ReLU is applied
functionally; dropout 0.5 after `relu(fc1)`.

[AI-REASONED PROVISIONAL ANALYSIS] A 3×3 filter that detects "three of a kind
in a horizontal line" is reused, by weight sharing, across all four winning
rows; the same holds for columns. A diagonal filter also fires on every
*short* diagonal of the board, but only two diagonals can win, so which
responses count has to be worked out by position, later, in `fc1`. Rows and
columns get a convolution-friendly detector; diagonals do not. If this is
right, giving the first layer a **whole-board** view should close the gap.

The competing explanation is **exposure**: diagonal wins may simply be rarer in
self-play, so the network practised them less. These two predict different
things (§4), and the first measurement below separates them at no training
cost.

## 3. What to run, in priority order

### Step 0 — measurements on existing checkpoints (no training)

On champYb's own self-play (and its training buffer, if kept), report:

- [ ] **share of won games by the winning group's kind**: row / column /
      diagonal / 2×2 square, normalised by the number of groups of that kind
      (4 / 4 / 2 / 9);
- [ ] the same for **immediate-win opportunities offered** (positions where the
      mover can complete a group of that kind), and the share of them taken.

If diagonal opportunities are as frequent per group as the others and taken as
often, exposure is not the explanation and Step 1 is the informative arm.

### Step 1 — the receptive-field arm (the main test)

**One change only**: `conv1` gets `kernel_size=7, padding=3`, so every unit
sees the whole 4×4 board with position-specific weights. Everything else —
channels, `conv2`, `fc1`, heads, losses, opponents, epochs — stays as in the
reference recipe.

- Output shapes are unchanged (`conv1` and `conv2` still produce `C × 4 × 4`,
  `fc1` is still 512), so **every interpretability pipeline re-runs on it
  without code changes**.
- `conv1` grows from 18·16·9 to 18·16·49 weights (~2.6 k → ~14 k). Report the
  parameter count; at this scale it is not a capacity confound.
- Train it as a **matched pair** with the reference arm: same seeds (≥ 2), same
  initialisation scheme, same epochs. Seed siblings of one recipe tie
  head-to-head (Ya vs Yb 49.1 %), so one seed per arm cannot separate the
  recipe from luck.
- The **reference arm** is whichever recipe is current — champYb's, or the
  legality-trained one if that has become the baseline. Never stack a geometry
  change and a legality change in a single arm.

### Step 2 — optional arms (only if Step 1 is ambiguous)

| arm | change | what it isolates |
|---|---|---|
| no-conv | replace both convs by a linear layer over the flattened input, keeping a 512-wide `fc1` | removes the convolutional bias entirely; loses the `conv*` hooks, keeps `fc1` |
| D4 augmentation | train on random rotations / reflections of each transition (transform the board and the place-action index together; the piece and the select action are unchanged) | forces symmetric treatment of rows ↔ columns and main ↔ anti diagonal. It does **not** turn diagonals into rows, so it tests exposure and equivariance, not the diagonal gap directly |

## 4. What each outcome would mean

Written before any result exists, so the reading cannot be fitted afterwards.

| outcome on the Step-1 arm | reading |
|---|---|
| diagonal DAS-1 rises to the others' level (≥ 0.95), rows / columns / squares unchanged | **locality / weight sharing** caused the gap |
| diagonal gap unchanged, and Step 0 found diagonal opportunities rarer | **exposure**; a curriculum or reweighting is the next arm, not architecture |
| diagonal gap unchanged, exposure equal | neither; the cause sits in `fc1` or the training objective |
| gap shrinks partly | both contribute; report the size, not a verdict |

We measure the DAS-1 numbers on our side (the 3B-causal pipeline), on the same
seeds and SAE recipe as champYb, so the comparison is like-for-like.

## 5. The comparability contract (unchanged from the 2026-09-12 guidance)

Keep fixed, unless an arm above changes it on purpose and says so:

- trunk shape and widths (`conv1` 16, `conv2` 32 on 4×4, `fc1` 512), and
  **nothing between `fc1` and the heads**;
- input encoding (board one-hot 16 × 4 × 4 + 32-d aux: offered piece ⊕
  available mask);
- functional ReLU (hooks capture the **pre-activation**), tanh outputs,
  two-head phase-routed design, dropout 0.5 at `fc1`;
- the game engine and position protocol (four opponent modes, aggregate then
  deduplicate, `mode_2x2=True`);
- **no hand-engineered line or threat features** in the input. They would put
  the concept under study into the input and make every interpretability
  result about it circular.

## 6. Acceptance: competence only

Choose checkpoints on **playing strength**, never on interpretability results
(DAS-1, dictionary coverage): selecting a champion because it makes the
analysis look good makes the comparison circular.

| criterion | champYb, for reference | target |
|---|---|---|
| head-to-head vs the reference arm | — | report; ≥ 45 % to be compared on equal footing |
| vs MinimaxBot depth 2 | 44.5 % | report |
| audit A — takes an immediate win | 97.2 % | ≥ 97 % |
| audit B — avoids handing over a losing piece | 98.6 % | ≥ 98 % |

If the Step-1 arm is clearly weaker, it is still useful: we report it beside
champYb as a second point on the competence axis, never as a silent swap.

## 7. Handoff checklist

For each accepted checkpoint, ship:

- [ ] the trained checkpoint and its **untrained twin** (`E_0000`, same init);
- [ ] intermediate checkpoints (e.g. every 1,000 epochs), so we can ask when
      the diagonal representation appears;
- [ ] full training config, seed, epochs, trainer git commit, Quartopy version;
- [ ] an explicit **architecture record**, e.g.
      `geometry_arm: {conv1_kernel: 7, conv1_padding: 3, augmentation: none}`,
      plus the masking record (which losses mask illegal actions);
- [ ] benchmark results (JSONL) and the Step-0 tables.

On our side, onboarding follows `configs/models/README.md`: a
`configs/models/champ<Tag>.yaml` (with the architecture record), positions →
activations → the champYb SAE recipe (JumpReLU, L0 64, 8×, seeds 42/43/44) →
3A → `configs/3B-causal/champ<Tag>.yaml`, then
`scripts/geometry_3b_wave1c.py --runs=<the new run summaries>` for the
per-geometry tables.
