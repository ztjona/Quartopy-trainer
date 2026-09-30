# -*- coding: utf-8 -*-
"""Tests A/B/F/G for several checkpoints on ONE shared state set.

audit.py samples each net's own self-play states, so Test A/B differ partly
because the nets visit different positions. This scores every net on the same
positions (sampled from a reference net) so the deltas are head quality only.

Usage: python shared_state_audit.py REF_EXP EXP [EXP ...]
"""
from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis", "qselect_diagnostics"))
sys.path.insert(0, os.path.dirname(__file__))

from _common import load_checkpoint  # noqa: E402
import audit  # noqa: E402

N_STATES = 2000
SEED = 42


def main() -> None:
    ref, *exps = sys.argv[1:]
    all_exps = [ref] + exps

    ref_net, ref_cfg = load_checkpoint(ref, epoch=10000)
    print(f"Sampling {N_STATES} PLACE + SELECT states from {ref} (seed {SEED}) …")
    place_states, select_states = audit.sample_states(
        ref_net, n_states=N_STATES, seed=SEED
    )
    print(f"  got {len(place_states)} PLACE / {len(select_states)} SELECT states\n")

    out = {}
    for e in all_exps:
        net, cfg = load_checkpoint(e, epoch=10000)
        abc = audit.run_tests_abc(net, place_states, select_states, use_hot_head=True)
        fg = audit.run_tests_fg(net, place_states, select_states)
        out[e] = {**abc, **fg}

    w = 18
    labels = [e.split("(")[0] + "(" + e.split("(")[1][0] + ")" for e in all_exps]
    print("\n" + "=" * (44 + w * len(all_exps)))
    print(f"SHARED STATE SET (sampled from {ref})")
    print("=" * (44 + w * len(all_exps)))
    print(f"{'metric':<44}" + "".join(f"{l:>{w}}" for l in labels))
    print("-" * (44 + w * len(all_exps)))

    def row(label, fn):
        print(f"{label:<44}" + "".join(f"{fn(out[e]):>{w}}" for e in all_exps))

    def pct(x):
        return "n/a" if x is None else f"{100 * x:.2f}%"

    def dig(r, *ks):
        for k in ks:
            if r is None:
                return None
            r = r.get(k)
        return r

    row("Test A winning placement", lambda r: pct(dig(r, "test_A_winning_placement", "accuracy")))
    row("Test B losing-piece avoidance", lambda r: pct(dig(r, "test_B_losing_piece_avoidance", "accuracy")))
    row("  -> HOT-GIVE rate (select gate)", lambda r: pct(1 - dig(r, "test_B_losing_piece_avoidance", "accuracy")))
    row("Test B via aux hot head", lambda r: pct(dig(r, "test_B_hot_head", "accuracy")))
    row("  hot-head / select agreement", lambda r: pct(dig(r, "test_B_hot_head", "agreement_with_select")))
    row("Test F illegal top-1 PLACE", lambda r: pct(dig(r, "test_F_raw_illegal_top1", "place", "rate")))
    row("Test F illegal top-1 SELECT", lambda r: pct(dig(r, "test_F_raw_illegal_top1", "select", "rate")))
    row("Test G trap rate (static)", lambda r: pct(dig(r, "test_G_trap_avoidance", "trap_rate")))
    row("Test C offered-piece sensitivity", lambda r: f"{dig(r, 'test_C_offered_piece_sensitivity', 'mean_distinct_fraction'):.4f}")
    print()
    r0 = out[all_exps[0]]
    print(f"n_winnable (Test A) = {dig(r0, 'test_A_winning_placement', 'n_winnable')}  "
          f"n_auditable (Test B) = {dig(r0, 'test_B_losing_piece_avoidance', 'n_auditable')}  "
          f"n_decisive (Test G) = {dig(r0, 'test_G_trap_avoidance', 'n_decisive')}")


if __name__ == "__main__":
    main()
