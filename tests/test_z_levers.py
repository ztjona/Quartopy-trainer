"""Tests for the Z-series levers (legality forfeit target + depth-3 trap head).

Run with:
    python tests/test_z_levers.py

Covers:
  1. Position-index / piece-index conventions the fast engine relies on.
  2. Fast bit-attribute win/hot engine == quartopy Board.check_win (both modes).
  3. _trap_cell_mask == brute force built on quartopy + _hot_piece_mask, and the
     audit's encoding path (_encoding_attr_cells + _trap_cells) agrees with it.
  4. illegal_forfeit_aux_loss: strict no-op at λ=0 (no forward, RNG untouched);
     gradient reaches illegal slots of the row's own head only.
  5. trap_head_aux_loss: finite on S4HotTrap; no-op on S4Hot / λ=0.
  6. S4HotTrap shares S4Hot's initialisation on every shared layer.
  7. gen_experience_unified_autoreg emits target_trap_cell consistent with the
     stored state (select rows zero, place labels ⊆ legal cells).
  8. audit.run_tests_fg smoke.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "analysis" / "competence_audit"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch
from tensordict import TensorDict
from quartopy import Board, Piece

from bot.random_bot import Quarto_bot as RandomBot
from models.CNN_autoreg_sa import (
    QuartoCNNAutoregUnifiedS4Hot,
    QuartoCNNAutoregUnifiedS4HotTrap,
)
from QuartoRL.RL_functions import (
    PHASE_PLACE,
    PHASE_SELECT,
    _board_attr_cells,
    _fast_hot,
    _fast_wins,
    _hot_piece_mask,
    _lines_by_cell,
    _piece_attrs,
    _trap_cell_mask,
    _trap_cells,
    gen_experience_unified_autoreg,
    illegal_forfeit_aux_loss,
    trap_head_aux_loss,
)


def _check_win(board: Board, mode_2x2: bool) -> bool:
    res = board.check_win(mode_2x2=mode_2x2)
    return res[0] if isinstance(res, tuple) else bool(res)


def _random_board(rng: random.Random, n_pieces: int, mode_2x2: bool):
    """Random non-terminal board: returns (board, placed_piece_indices) or None."""
    board = Board("t", storage=False, rows=4, cols=4)
    pool = list(range(16))
    rng.shuffle(pool)
    placed = []
    for piece_idx in pool[:n_pieces]:
        piece = Piece.from_index(piece_idx)
        empties = [(r, c) for r in range(4) for c in range(4) if board.is_empty(r, c)]
        rng.shuffle(empties)
        for r, c in empties:
            board.put_piece(piece, r, c)
            if not _check_win(board, mode_2x2):
                placed.append(piece_idx)
                break
            board.board[r][c] = 0
        else:
            return None
    return board, placed


def test_index_conventions():
    ref = Board("t", storage=False, rows=4, cols=4)
    for i in range(16):
        assert tuple(ref.get_position_index(i)) == (i // 4, i % 4), i
        assert ref.pos2index(i // 4, i % 4) == i, i
        assert int(Piece.from_index(i).index()) == i, i
    assert len(set(_piece_attrs())) == 16
    print("[ok] position index is row-major; piece index round-trips")


def test_fast_engine_matches_quartopy():
    rng = random.Random(0)
    n_checked = 0
    for mode_2x2 in (True, False):
        lbc = _lines_by_cell(mode_2x2)
        for _ in range(150):
            made = _random_board(rng, rng.randint(3, 12), mode_2x2)
            if made is None:
                continue
            board, placed = made
            serial = board.serialize()
            cells = _board_attr_cells(serial)
            available = [i for i in range(16) if i not in placed]
            for q in available:
                piece = Piece.from_index(q)
                for e in range(16):
                    r, c = e // 4, e % 4
                    if not board.is_empty(r, c):
                        continue
                    board.put_piece(piece, r, c)
                    expected = _check_win(board, mode_2x2)
                    board.board[r][c] = 0
                    assert _fast_wins(cells, _piece_attrs()[q], e, lbc) == expected
                    n_checked += 1
            hot_ref = _hot_piece_mask(serial, set(available), mode_2x2)
            for q in available:
                assert _fast_hot(cells, _piece_attrs()[q], lbc) == bool(hot_ref[q])
    assert n_checked > 1000, n_checked
    print(f"[ok] fast win/hot engine == quartopy check_win ({n_checked} placements)")


def _trap_bruteforce(serial: str, offered: int, available: list[int], mode_2x2: bool):
    board = Board.serialized_2_board(serial)
    piece = Piece.from_index(offered)
    out = np.zeros(16, dtype=np.float32)
    for e in range(16):
        r, c = e // 4, e % 4
        if not board.is_empty(r, c):
            continue
        board.put_piece(piece, r, c)
        wins = _check_win(board, mode_2x2)
        after = board.serialize()
        board.board[r][c] = 0
        if wins or not available:
            continue
        hot = _hot_piece_mask(after, set(available), mode_2x2)
        if all(hot[q] > 0 for q in available):
            out[e] = 1.0
    return out


def test_trap_mask_matches_bruteforce():
    from audit import _encoding_attr_cells  # type: ignore

    rng = random.Random(1)
    n_states = n_traps = 0
    for mode_2x2 in (True, False):
        for _ in range(250):
            made = _random_board(rng, rng.randint(5, 12), mode_2x2)
            if made is None:
                continue
            board, placed = made
            pool = [i for i in range(16) if i not in placed]
            offered = rng.choice(pool)
            available = [i for i in pool if i != offered]
            serial = board.serialize()
            fast = _trap_cell_mask(serial, offered, set(available), mode_2x2)
            brute = _trap_bruteforce(serial, offered, available, mode_2x2)
            np.testing.assert_array_equal(fast, brute)
            enc = _trap_cells(
                _encoding_attr_cells(Board.deserialize(serial)), offered, available, mode_2x2
            )
            np.testing.assert_array_equal(enc, fast)
            n_states += 1
            n_traps += int(fast.sum() > 0)
    assert n_traps > 10, n_traps  # the label is not trivially empty
    print(f"[ok] trap label == brute force on {n_states} states ({n_traps} with a trap)")


class _FakeNet(torch.nn.Module):
    """Returns learnable per-row Q tensors so gradients can be inspected."""

    def __init__(self, batch: int):
        super().__init__()
        self.qp = torch.nn.Parameter(torch.zeros(batch, 16))
        self.qs = torch.nn.Parameter(torch.zeros(batch, 16))
        self.calls = 0

    def forward(self, x_board, x_aux, phase=None):
        self.calls += 1
        return torch.tanh(self.qp), torch.tanh(self.qs)


def _batch(phase: list[int], valid: np.ndarray, extra: dict | None = None) -> TensorDict:
    b = len(phase)
    data = {
        "state_board": torch.zeros(b, 16, 4, 4),
        "state_aux": torch.zeros(b, 32),
        "phase": torch.tensor(phase, dtype=torch.int64),
        "valid_mask": torch.tensor(valid, dtype=torch.float32),
    }
    data.update(extra or {})
    return TensorDict(data, batch_size=[b])


def test_illegal_loss_noop_and_masking():
    valid = np.ones((4, 16), dtype=np.float32)
    valid[0, [1, 2]] = 0  # place row: 2 occupied cells
    valid[2, [5]] = 0     # select row: 1 unavailable piece
    batch = _batch([PHASE_PLACE, PHASE_PLACE, PHASE_SELECT, PHASE_SELECT], valid)

    net = _FakeNet(4)
    state = torch.get_rng_state()
    out = illegal_forfeit_aux_loss(net, batch, lambda_illegal=0.0)
    assert float(out) == 0.0 and net.calls == 0
    assert torch.equal(state, torch.get_rng_state())

    loss = illegal_forfeit_aux_loss(net, batch, lambda_illegal=1.0)
    assert net.calls == 1 and torch.isfinite(loss) and float(loss) > 0
    # q = tanh(0) = 0 -> SmoothL1(0, -1) = 0.5 per illegal slot, mean over 3 slots
    assert abs(float(loss) - 0.5) < 1e-6, float(loss)
    loss.backward()
    gp, gs = net.qp.grad, net.qs.grad
    assert (gp[0, [1, 2]] > 0).all() and gp[0].abs().sum() == gp[0, [1, 2]].abs().sum()
    assert gp[1:].abs().sum() == 0          # legal place row / select rows: no place grad
    assert (gs[2, 5] > 0) and gs.abs().sum() == gs[2, 5].abs()
    all_legal = _batch([PHASE_PLACE], np.ones((1, 16), dtype=np.float32))
    assert float(illegal_forfeit_aux_loss(_FakeNet(1), all_legal, lambda_illegal=1.0)) == 0.0
    print("[ok] forfeit loss: λ=0 no-op (no forward, RNG untouched); grads only on illegal slots")


def test_trap_loss():
    valid = np.ones((3, 16), dtype=np.float32)
    valid[0, :4] = 0
    trap = np.zeros((3, 16), dtype=np.float32)
    trap[0, 7] = 1.0
    batch = _batch(
        [PHASE_PLACE, PHASE_SELECT, PHASE_PLACE],
        valid,
        {"target_trap_cell": torch.tensor(trap)},
    )
    trap_net = QuartoCNNAutoregUnifiedS4HotTrap()
    loss = trap_head_aux_loss(trap_net, batch, lambda_trap=1.0)
    assert torch.isfinite(loss) and float(loss) > 0
    loss.backward()
    assert trap_net.fc_trap.weight.grad.abs().sum() > 0
    assert trap_net.fc2_place.weight.grad is None  # scaffold only: heads untouched
    assert float(trap_head_aux_loss(trap_net, batch, lambda_trap=0.0)) == 0.0
    assert float(trap_head_aux_loss(QuartoCNNAutoregUnifiedS4Hot(), batch, lambda_trap=1.0)) == 0.0
    print("[ok] trap loss: finite on S4HotTrap, trunk+fc_trap only; no-op on S4Hot / λ=0")


def test_s4hottrap_shares_s4hot_init():
    torch.manual_seed(7)
    hot = QuartoCNNAutoregUnifiedS4Hot()
    torch.manual_seed(7)
    trap = QuartoCNNAutoregUnifiedS4HotTrap()
    hot_sd, trap_sd = hot.state_dict(), trap.state_dict()
    assert set(trap_sd) - set(hot_sd) == {"fc_trap.weight", "fc_trap.bias"}
    for k, v in hot_sd.items():
        assert torch.equal(v, trap_sd[k]), k
    hot.eval(), trap.eval()
    board, aux = torch.rand(2, 16, 4, 4), torch.rand(2, 32)
    with torch.no_grad():
        for a, b in zip(hot(board, aux), trap(board, aux)):
            torch.testing.assert_close(a, b)
    print("[ok] S4HotTrap == S4Hot on every shared layer at the same seed")


def test_gen_experience_trap_labels():
    from audit import _encoding_attr_cells  # type: ignore

    random.seed(3)
    exp = gen_experience_unified_autoreg(
        p1_bot=RandomBot(),
        p2_bot=RandomBot(),
        n_last_states=16,
        number_of_matches=60,
        mode_2x2=True,
        REWARD_FUNCTION_TYPE="final",
        emit_trap_mask=True,
    )
    trap = exp["target_trap_cell"].cpu().numpy()
    phase = exp["phase"].cpu().numpy()
    valid = exp["valid_mask"].cpu().numpy()
    boards = exp["state_board"].cpu().numpy()
    aux = exp["state_aux"].cpu().numpy()
    assert trap.shape == valid.shape
    assert (trap[phase == PHASE_SELECT] == 0).all()
    assert (trap <= valid).all()  # labels only on legal cells
    n_checked = 0
    for i in np.flatnonzero(phase == PHASE_PLACE):
        offered = int(np.argmax(aux[i, :16]))
        available = [q for q in range(16) if aux[i, 16 + q] > 0.5]
        expect = _trap_cells(_encoding_attr_cells(boards[i]), offered, available, True)
        np.testing.assert_array_equal(trap[i], expect)
        n_checked += 1
    assert trap.sum() > 0, "no trap labels in 60 random games"
    off = gen_experience_unified_autoreg(
        p1_bot=RandomBot(), p2_bot=RandomBot(), n_last_states=4,
        number_of_matches=5, mode_2x2=True, REWARD_FUNCTION_TYPE="final",
    )
    assert float(off["target_trap_cell"].sum()) == 0.0
    print(f"[ok] gen_experience trap labels consistent with stored state ({n_checked} place rows)")


def test_run_tests_fg_smoke():
    from audit import run_tests_fg, sample_states  # type: ignore

    net = QuartoCNNAutoregUnifiedS4Hot()
    net.eval()
    place, select = sample_states(net, n_states=60, seed=0)
    out = run_tests_fg(net, place, select)
    for head in ("place", "select"):
        rate = out["test_F_raw_illegal_top1"][head]["rate"]
        assert rate is None or 0.0 <= rate <= 1.0
    g = out["test_G_trap_avoidance"]
    assert g["trap_rate"] is None or 0.0 <= g["trap_rate"] <= 1.0
    print(f"[ok] run_tests_fg smoke: F place={out['test_F_raw_illegal_top1']['place']['rate']}"
          f" select={out['test_F_raw_illegal_top1']['select']['rate']}  G={g}")


if __name__ == "__main__":
    test_index_conventions()
    test_fast_engine_matches_quartopy()
    test_trap_mask_matches_bruteforce()
    test_illegal_loss_noop_and_masking()
    test_trap_loss()
    test_s4hottrap_shares_s4hot_init()
    test_gen_experience_trap_labels()
    test_run_tests_fg_smoke()
    print("\nAll Z-lever tests passed.")
