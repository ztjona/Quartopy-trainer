# -*- coding: utf-8 -*-
"""Where did the Za forfeit target actually land?

For each checkpoint: self-play a training-distribution batch, then report the
Q distribution on ILLEGAL slots vs LEGAL slots, per head, and how the illegal
values sit relative to the oracle's legal targets (safe ~0, hot ~-0.99) and
the forfeit target (-1).

Usage: python illegal_q_probe.py EXP [EXP ...]
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis", "qselect_diagnostics"))

from _common import load_checkpoint  # noqa: E402
from bot.CNN_unified_bot import Quarto_bot as Quarto_unified_bot  # noqa: E402
from bot.minimax_bot import MinimaxBot  # noqa: E402
from QuartoRL.RL_functions import (  # noqa: E402
    PHASE_PLACE,
    PHASE_SELECT,
    gen_experience_unified_autoreg,
)

N_MATCHES = 400
N_LAST_STATES = 4
SEED = 4242


def q_stats(v: np.ndarray) -> str:
    if v.size == 0:
        return "   (empty)"
    return (
        f"n={v.size:>6}  mean={v.mean():+.4f}  p05={np.percentile(v,5):+.4f}  "
        f"p50={np.percentile(v,50):+.4f}  p95={np.percentile(v,95):+.4f}  max={v.max():+.4f}"
    )


def run(exp: str) -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    net, cfg = load_checkpoint(exp, epoch=10000)
    print("=" * 96)
    print(f"{exp}   epoch {cfg['epoch']}   {cfg['architecture']}")
    print("=" * 96)

    p1 = Quarto_unified_bot(model=net, deterministic=False, temperature=2.0)
    p2 = Quarto_unified_bot(model=net, deterministic=False, temperature=2.0)
    exp_batch = gen_experience_unified_autoreg(
        p1_bot=p1,
        p2_bot=p2,
        n_last_states=N_LAST_STATES,
        number_of_matches=N_MATCHES,
        verbose=False,
        PROGRESS_MESSAGE="",
        mode_2x2=True,
        REWARD_FUNCTION_TYPE="final",
        COLLECT_BOARDS=False,
        select_oracle=MinimaxBot(depth=2),
    )

    phase = exp_batch["phase"].cpu().numpy().astype(int)
    vm = exp_batch["valid_mask"].cpu().numpy()
    tgt = exp_batch["target_sel_minimax"].cpu().numpy()
    tmask = exp_batch["target_sel_minimax_mask"].cpu().numpy()

    with torch.no_grad():
        qp, qs = net(
            exp_batch["state_board"],
            exp_batch["state_aux"],
            phase=exp_batch["phase"].to(torch.int64),
        )
    qp = qp.cpu().numpy()
    qs = qs.cpu().numpy()

    for name, head_q, rows in (
        ("PLACE  (Q_place)", qp, phase == PHASE_PLACE),
        ("SELECT (Q_select)", qs, phase == PHASE_SELECT),
    ):
        q = head_q[rows]
        m = vm[rows]
        legal = q[m > 0]
        illegal = q[m <= 0]
        print(f"\n-- {name}   rows={rows.sum()}")
        print(f"   illegal slots : {q_stats(illegal)}")
        print(f"   legal   slots : {q_stats(legal)}")
        # how often does the top-1 over ALL 16 land on an illegal slot
        big_neg = np.where(m > 0, q, -np.inf)
        best_legal = big_neg.max(axis=1)
        big_ill = np.where(m <= 0, q, -np.inf)
        has_ill = np.isfinite(big_ill).any(axis=1)
        best_illegal = big_ill.max(axis=1)
        sel = has_ill
        frac = float((best_illegal[sel] > best_legal[sel]).mean())
        margin = best_legal[sel] - best_illegal[sel]
        print(
            f"   argmax-illegal (all rows, incl. forced): {100*frac:.2f}%   "
            f"median margin best_legal-best_illegal = {np.median(margin):+.4f}"
        )
        # separation: does the head put illegal BELOW every legal slot?
        worst_legal = np.where(m > 0, q, +np.inf).min(axis=1)
        fully_sep = float((best_illegal[sel] < worst_legal[sel]).mean())
        print(f"   illegal strictly below ALL legal slots : {100*fully_sep:.2f}% of rows")

    # SELECT: split legal slots by the oracle label the training loss used
    rows = phase == PHASE_SELECT
    q = qs[rows]
    m = vm[rows]
    t = tgt[rows]
    tm = tmask[rows]
    supervised = (tm > 0) & (m > 0)
    safe = supervised & (t > -0.5)
    hot = supervised & (t <= -0.5)
    print("\n-- SELECT legal slots, split by frozen oracle target")
    print(f"   safe (target~0)   : {q_stats(q[safe])}")
    print(f"   hot  (target~-0.99): {q_stats(q[hot])}")
    print(f"   ILLEGAL (target -1): {q_stats(q[m <= 0])}")
    print(
        f"   oracle target values: safe mean={t[safe].mean():+.4f}  hot mean={t[hot].mean():+.4f}"
    )
    # illegal-slot count balance between the two heads (the loss normaliser)
    n_ill_place = int((vm[phase == PHASE_PLACE] <= 0).sum())
    n_ill_select = int((vm[phase == PHASE_SELECT] <= 0).sum())
    tot = n_ill_place + n_ill_select
    print(
        f"\n-- forfeit-loss normaliser share: PLACE {n_ill_place}/{tot} "
        f"({100*n_ill_place/tot:.1f}%)   SELECT {n_ill_select}/{tot} ({100*n_ill_select/tot:.1f}%)"
    )
    print()


if __name__ == "__main__":
    for e in sys.argv[1:]:
        run(e)
