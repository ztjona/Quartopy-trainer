"""Regression tests for MinimaxBot's place->select sign fix (2026-09-14, Z-series).

Run with:
    python tests/test_minimax_bot.py

In Quarto the player who places also selects the next piece, so MinimaxBot must
negate the value on the place->select edge. Before the fix it did not: PLACE
search at depth >= 3 preferred cells that leave every give losing, and SELECT
search at depth >= 4 was subtly wrong. Covers:
  1. Depth <= 2 semantics unchanged (every trained oracle used depth 2):
     select score = 101 iff the piece is hot, place score = 102 iff it wins.
  2. MinimaxBot's best-action sets == an independent reference search
     (select depth 3/4, place depth 3) on random positions.
  3. MinimaxBot(depth=3) never places into a depth-3 trap when a safe cell exists.
"""

from __future__ import annotations

import copy
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quartopy import Piece, QuartoGame

from bot.minimax_bot import MinimaxBot, best_action_set
from bot.random_bot import Quarto_bot as RandomBot
from QuartoRL.RL_functions import _fast_hot, _fast_wins, _lines_by_cell, _piece_attrs, _trap_cells

LBC = _lines_by_cell(True)
ATTRS = _piece_attrs()


def _cells(game: QuartoGame) -> list[int]:
    cells = [-1] * 16
    for i in range(16):
        r, c = game.game_board.get_position_index(i)
        p = game.game_board.board[r][c]
        if isinstance(p, Piece):
            cells[i] = ATTRS[int(p.index())]
    return cells


def _random_state(rng: random.Random, n: int, phase: str) -> QuartoGame | None:
    g = QuartoGame(player1=RandomBot(), player2=RandomBot(), mode_2x2=True)
    for _ in range(n):
        piece = rng.choice(g.storage_board.get_valid_pieces())
        g.storage_board.remove_piece(*g.storage_board.find_piece(piece))
        cells = _cells(g)
        a = ATTRS[int(piece.index())]
        moves = [e for e in range(16) if cells[e] < 0 and not _fast_wins(cells, a, e, LBC)]
        if not moves:
            return None
        g.game_board.put_piece(piece, *g.game_board.get_position_index(rng.choice(moves)))
    if phase == "select":
        g.pick, g.selected_piece = True, None
    else:
        piece = rng.choice(g.storage_board.get_valid_pieces())
        g.storage_board.remove_piece(*g.storage_board.find_piece(piece))
        g.selected_piece, g.pick = piece, False
    return g


# Independent reference: value for the player to act; the sign flips only when
# the move passes to the opponent (select -> opponent's place). Same depth
# convention as MinimaxBot (depth-0 node = 0; a PLACE node at depth >= 1 checks wins).
def _ref_place(cells, pool, a, d):
    if d == 0:
        return 0.0
    empties = [e for e in range(16) if cells[e] < 0]
    if not empties:
        return 0.0
    best = -1e9
    for e in empties:
        if _fast_wins(cells, a, e, LBC):
            return 100.0 + d
        c2 = list(cells)
        c2[e] = a
        best = max(best, _ref_select(c2, pool, d - 1))
    return best


def _ref_select(cells, pool, d):
    if d == 0 or not pool or all(x >= 0 for x in cells):
        return 0.0
    return max(-_ref_place(cells, [p for p in pool if p != q], q, d - 1) for q in pool)


def _top(scores: dict) -> set:
    m = max(scores.values())
    return {k for k, v in scores.items() if v == m}


def test_depth2_semantics_unchanged():
    rng = random.Random(0)
    n = 0
    while n < 40:
        phase = "select" if n % 2 == 0 else "place"
        g = _random_state(rng, rng.randint(3, 11), phase)
        if g is None:
            continue
        cells = _cells(g)
        scores, _ = MinimaxBot(depth=2).score_all_moves(g)
        if phase == "select":
            for p in g.storage_board.get_valid_pieces():
                hot = _fast_hot(cells, ATTRS[int(p.index())], LBC)
                assert scores[int(p.index())] == (101.0 if hot else 0.0)
        else:
            a = ATTRS[int(g.selected_piece.index())]
            for e, v in scores.items():
                assert v == (102.0 if _fast_wins(cells, a, e, LBC) else 0.0)
        n += 1
    print("[ok] depth-2 scores unchanged: select = hot rule, place = immediate win")


def test_matches_reference_search():
    rng = random.Random(1)
    counts = {"select_d3": 0, "select_d4": 0, "place_d3": 0}
    t = 0
    while min(counts.values()) < 40:
        t += 1
        phase = "select" if t % 2 == 0 else "place"
        g = _random_state(rng, rng.randint(7, 11), phase)
        if g is None:
            continue
        cells = _cells(g)
        pool_p = g.storage_board.get_valid_pieces()
        pool = [ATTRS[int(p.index())] for p in pool_p]
        idx_of = {ATTRS[int(p.index())]: int(p.index()) for p in pool_p}
        if phase == "select":
            for d in (3, 4):
                ref = {idx_of[q]: -_ref_place(cells, [p for p in pool if p != q], q, d - 1) for q in pool}
                got, kind = MinimaxBot(depth=d).score_all_moves(g)
                assert best_action_set(got, kind) == _top(ref), (d, got, ref)
                counts[f"select_d{d}"] += 1
        else:
            a = ATTRS[int(g.selected_piece.index())]
            ref = {}
            for e in range(16):
                if cells[e] >= 0:
                    continue
                if _fast_wins(cells, a, e, LBC):
                    ref[e] = 103.0
                else:
                    c2 = list(cells)
                    c2[e] = a
                    ref[e] = _ref_select(c2, pool, 2)
            got, kind = MinimaxBot(depth=3).score_all_moves(g)
            assert best_action_set(got, kind) == _top(ref), (got, ref)
            counts["place_d3"] += 1
    print(f"[ok] best-action sets == reference search {counts}")


def test_depth3_avoids_traps():
    rng = random.Random(2)
    decisive = 0
    while decisive < 25:
        g = _random_state(rng, rng.randint(6, 11), "place")
        if g is None:
            continue
        cells = _cells(g)
        offered = int(g.selected_piece.index())
        pool = [int(p.index()) for p in g.storage_board.get_valid_pieces()]
        a = ATTRS[offered]
        empties = [e for e in range(16) if cells[e] < 0]
        if any(_fast_wins(cells, a, e, LBC) for e in empties):
            continue
        trap = _trap_cells(cells, offered, pool, True)
        traps = {e for e in empties if trap[e] > 0}
        if not traps or len(traps) == len(empties):
            continue
        r, c = MinimaxBot(depth=3).place_piece(copy.deepcopy(g), g.selected_piece)
        assert g.game_board.pos2index(r, c) not in traps
        decisive += 1
    print(f"[ok] MinimaxBot(depth=3) avoids depth-3 traps ({decisive} decisive positions)")


if __name__ == "__main__":
    test_depth2_semantics_unchanged()
    test_matches_reference_search()
    test_depth3_avoids_traps()
    print("\nAll MinimaxBot tests passed.")
