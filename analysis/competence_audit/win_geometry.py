# -*- coding: utf-8 -*-
"""Win geometry: which kind of group (row / column / diagonal / 2x2) wins are
offered on, taken on, and won on.

Step 0 of champ-recommendations.md (the interp repo found champYb represents
diagonal threats less cleanly than rows/columns/squares). Separates the
*exposure* explanation (diagonal wins are rarer in play) from the *locality*
one (conv1's 3x3 weight sharing suits rows/columns, not the 2 winning
diagonals) before any training.

Per placement decision of each side we record, for every group kind K:
  * offered  — at least one empty cell completes a K group with the held piece;
  * pure     — offered, and every winning cell wins only via K groups;
  * taken    — the chosen cell completes some group (the decision was won).
Per game: the kind(s) of the group the final placement completed.

Rates are reported raw and per group (÷ 4 rows / 4 columns / 2 diagonals /
9 squares) so kinds with different group counts compare.

Regimes (all mode_2x2=True):
  selfplay_T2    — agent vs itself, T=2: the training self-play temperature,
                   the closest proxy for the replay buffer (not kept on disk);
  selfplay_T0.1  — agent vs itself, T=0.1: the per-epoch contest setting;
  punishing      — argmax agent vs the punishing bot (the autopsy gate), both
                   colours; adds the group kind of each game the agent lost.

Output: competence_audit/results/<exp>/win_geometry.jsonl (one record per regime).

Usage:
  python analysis/competence_audit/win_geometry.py --exp EXP [--n-games N]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import torch
from tqdm.auto import tqdm

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
for p in (ROOT, THIS_DIR, os.path.join(ROOT, "analysis", "qselect_diagnostics")):
    if p not in sys.path:
        sys.path.insert(0, p)

from quartopy import BotAI, QuartoGame  # noqa: E402

from bot.CNN_unified_bot import Quarto_bot as Quarto_unified_bot  # noqa: E402
from _common import load_checkpoint  # noqa: E402
from loss_autopsy import RESULTS_DIR, _PunishingBot, _game_cells  # noqa: E402
from QuartoRL.RL_functions import _lines_by_cell, _piece_attrs  # noqa: E402

KINDS = ("row", "col", "diag", "square")
N_GROUPS = {"row": 4, "col": 4, "diag": 2, "square": 9}


def _kind(line: tuple[int, ...]) -> str:
    rows = {x // 4 for x in line}
    cols = {x % 4 for x in line}
    if len(rows) == 1:
        return "row"
    if len(cols) == 1:
        return "col"
    if len(rows) == 4:
        return "diag"
    return "square"


def _completed_kinds(cells: list[int], a: int, cell: int, lbc) -> set[str]:
    """Kinds of every group that placing attributes ``a`` at ``cell`` completes."""
    out = set()
    for line in lbc[cell]:
        and1 = and0 = 0xF
        full = True
        for x in line:
            v = a if x == cell else cells[x]
            if v < 0:
                full = False
                break
            and1 &= v
            and0 &= ~v & 0xF
        if full and (and1 or and0):
            out.add(_kind(line))
    return out


class _GeometryRecorder(BotAI):
    """Pass-through that classifies each placement decision by win geometry."""

    def __init__(self, inner: BotAI, tally: Counter, lbc, attrs):
        self.inner, self.tally, self.lbc, self.attrs = inner, tally, lbc, attrs
        self.last_completed: set[str] = set()

    @property
    def name(self) -> str:
        return self.inner.name

    def select(self, game, ith_option: int = 0, *args, **kwargs):
        return self.inner.select(game, ith_option, *args, **kwargs)

    def place_piece(self, game, piece, ith_option: int = 0, *args, **kwargs):
        rc = self.inner.place_piece(game, piece, ith_option, *args, **kwargs)
        if ith_option != 0:
            return rc
        cells = _game_cells(game.game_board)  # pre-placement
        a = self.attrs[int(piece.index())]
        by_cell = {
            e: _completed_kinds(cells, a, e, self.lbc) for e in range(16) if cells[e] < 0
        }
        chosen = by_cell.get(rc[0] * 4 + rc[1], set())
        self.last_completed = chosen
        win_cells = {e: k for e, k in by_cell.items() if k}
        t = self.tally
        t["decisions"] += 1
        if win_cells:
            t["decisions_with_win"] += 1
            t["taken_any"] += int(bool(chosen))
        offered = set().union(*win_cells.values()) if win_cells else set()
        for k in KINDS:
            if k in offered:
                t[f"offered_{k}"] += 1
                t[f"offered_{k}_taken"] += int(bool(chosen))
                t[f"offered_{k}_cells"] += sum(k in ks for ks in win_cells.values())
            if offered == {k}:
                t[f"pure_{k}"] += 1
                t[f"pure_{k}_taken"] += int(bool(chosen))
        return rc


def _play(p1, p2, n_games: int, desc: str):
    """Yield finished games."""
    for _ in tqdm(range(n_games), desc=desc, mininterval=0.5, leave=False):
        game = QuartoGame(player1=p1, player2=p2, mode_2x2=True)
        while not game.player_won and not game.game_board.is_full():
            game.play_turn()
            game.cambiar_turno()
        yield game


def _summarise(tally: Counter, wins_by_kind: Counter, n_games: int) -> dict:
    out: dict = {"decisions": tally["decisions"],
                 "decisions_with_win": tally["decisions_with_win"],
                 "taken_rate_any": _div(tally["taken_any"], tally["decisions_with_win"])}
    for k in KINDS:
        off = tally[f"offered_{k}"]
        out[k] = {
            "offered": off,
            "offered_per_decision": _div(off, tally["decisions"]),
            "offered_per_decision_per_group": _div(off, tally["decisions"] * N_GROUPS[k]),
            "winning_cells_per_group": _div(tally[f"offered_{k}_cells"], N_GROUPS[k]),
            "taken_rate": _div(tally[f"offered_{k}_taken"], off),
            "pure": tally[f"pure_{k}"],
            "pure_taken_rate": _div(tally[f"pure_{k}_taken"], tally[f"pure_{k}"]),
            "games_won": wins_by_kind[k],
            "games_won_share": _div(wins_by_kind[k], n_games),
            "games_won_per_group": _div(wins_by_kind[k], N_GROUPS[k]),
        }
    out["games_won_multi_kind"] = wins_by_kind["_multi"]
    return out


def _div(a, b):
    return None if not b else a / b


def run(exp: str, n_games: int, seed: int) -> list[dict]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    net, cfg = load_checkpoint(exp)
    lbc = _lines_by_cell(True)
    attrs = _piece_attrs()

    def agent(temperature: float, deterministic: bool):
        return Quarto_unified_bot(model=net, deterministic=deterministic,
                                  temperature=temperature)

    records = []
    for regime, temp in (("selfplay_T2", 2.0), ("selfplay_T0.1", 0.1)):
        tally, wins = Counter(), Counter()
        a = _GeometryRecorder(agent(temp, False), tally, lbc, attrs)
        b = _GeometryRecorder(agent(temp, False), tally, lbc, attrs)
        n_decided = 0
        for game in _play(a, b, n_games, regime):
            if game.winner_pos == game.TIE:
                continue
            n_decided += 1
            winner = a if game.winner_pos == "Player 1" else b
            _count_win(wins, winner.last_completed)
        rec = {"regime": regime, "temperature": temp, "games": n_games,
               "decided": n_decided, **_summarise(tally, wins, n_decided)}
        records.append(rec)

    # Agent argmax vs the punisher, both colours.
    tally, wins, lost_on = Counter(), Counter(), Counter()
    opp = _PunishingBot()
    opp_tally = Counter()
    n_dec = n_lost = 0
    for agent_p1 in (True, False):
        rec_a = _GeometryRecorder(agent(0.1, True), tally, lbc, attrs)
        rec_o = _GeometryRecorder(opp, opp_tally, lbc, attrs)
        p1, p2 = (rec_a, rec_o) if agent_p1 else (rec_o, rec_a)
        for game in _play(p1, p2, n_games // 2, f"punishing agent_p1={agent_p1}"):
            if game.winner_pos == game.TIE:
                continue
            n_dec += 1
            agent_won = (game.winner_pos == "Player 1") == agent_p1
            if agent_won:
                _count_win(wins, rec_a.last_completed)
            else:
                n_lost += 1
                _count_win(lost_on, rec_o.last_completed)
    rec = {"regime": "punishing", "games": 2 * (n_games // 2), "decided": n_dec,
           **_summarise(tally, wins, n_dec - n_lost),
           "lost": n_lost,
           "lost_by_kind": {k: lost_on[k] for k in KINDS},
           "lost_by_kind_per_group": {k: lost_on[k] / N_GROUPS[k] for k in KINDS},
           "opponent_offered_per_decision": {
               k: _div(opp_tally[f"offered_{k}"], opp_tally["decisions"]) for k in KINDS}}
    records.append(rec)

    meta = {"schema_version": 1, "timestamp": datetime.now(timezone.utc).isoformat(),
            "exp_name": exp, "epoch": cfg["epoch"], "architecture": cfg["architecture"],
            "seed": seed, "mode_2x2": True}
    for r in records:
        _emit_jsonl(exp, {"kind": "win_geometry", **meta, **r})
    return records


def _emit_jsonl(exp_name: str, record: dict) -> str:
    out_dir = os.path.join(RESULTS_DIR, exp_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "win_geometry.jsonl")
    with open(out_path, "a") as f:
        f.write(json.dumps(record) + "\n")
    return out_path


def _count_win(counter: Counter, kinds: set[str]) -> None:
    for k in kinds:
        counter[k] += 1
    if len(kinds) > 1:
        counter["_multi"] += 1


def _print(records: list[dict]) -> None:
    for r in records:
        print(f"\n== {r['regime']}  (decided games {r['decided']}, "
              f"decisions {r['decisions']}, taken|any win {_pct(r['taken_rate_any'])})")
        print(f"{'kind':<8}{'offered/dec':>12}{'/group':>9}{'taken':>8}"
              f"{'pure n':>8}{'pure taken':>11}{'won share':>10}{'won/group':>10}")
        for k in KINDS:
            d = r[k]
            print(f"{k:<8}{_pct(d['offered_per_decision']):>12}"
                  f"{_pct(d['offered_per_decision_per_group']):>9}{_pct(d['taken_rate']):>8}"
                  f"{d['pure']:>8}{_pct(d['pure_taken_rate']):>11}"
                  f"{_pct(d['games_won_share']):>10}{d['games_won_per_group']:>10.0f}")
        if "lost_by_kind" in r:
            print(f"agent lost {r['lost']}: by kind {r['lost_by_kind']}, "
                  f"per group { {k: round(v) for k, v in r['lost_by_kind_per_group'].items()} }")


def _pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--exp", required=True)
    p.add_argument("--n-games", type=int, default=5000,
                   help="games per regime (punishing: split between colours)")
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()
    _print(run(args.exp, args.n_games, args.seed))


if __name__ == "__main__":
    main()
