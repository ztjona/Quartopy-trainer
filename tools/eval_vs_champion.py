# -*- coding: utf-8 -*-

"""Win rate of an experiment's saved checkpoints against the champion.

Runs trained before trainRL.py's CHAMPION_RIVAL (2026-10-03) have no per-epoch
win rate vs the champion. This plays each saved checkpoint against it with the
training-contest protocol (both sides stochastic, T=0.1, mode_2x2, half the
matches as each colour) and writes a sidecar that compare_training.py plots in
place of bot_loss-BT. It never touches the pickle or the summary JSONL.

Output: results/<series>/<exp>.vs_<champion>.jsonl, one record per checkpoint.
Resumable: epochs already in the file are skipped.

Usage:
  eval_vs_champion.py <exp>... [--every=<n>] [--matches=<n>] [--seed=<s>]
  eval_vs_champion.py -h | --help

Options:
  --every=<n>    Evaluate every n-th epoch (multiples of n present on disk) [default: 50].
  --matches=<n>  Matches per checkpoint, split evenly between colours [default: 200].
  --seed=<s>     Base RNG seed; each checkpoint uses seed + epoch [default: 1234].
"""

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from docopt import docopt
from quartopy import play_games

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis" / "qselect_diagnostics"))

from _common import _list_checkpoints, load_checkpoint  # noqa: E402
from bot.CNN_unified_bot import Quarto_bot as Quarto_unified_bot  # noqa: E402
from models.CNN_autoreg_sa import QuartoCNNAutoregUnifiedS4Hot  # noqa: E402

CHAMPION = {
    "name": "champYb",
    "path": "CHECKPOINTS/Yb_hotChamp(3)0612_HOT_1.0_seedB/20260614_2031-Yb_hotChamp(3)0612_HOT_1.0_seedB_E_10000.pt",
    "model_class": QuartoCNNAutoregUnifiedS4Hot,
}
TEMPERATURE = 0.1  # trainRL.py TEMPERATURE_EXPLOIT and the rivals' temperature
MODE_2X2 = True


def sidecar_path(exp_name: str) -> Path:
    series = exp_name.split("(")[0]
    return ROOT / "results" / series / f"{exp_name}.vs_{CHAMPION['name']}.jsonl"


def play_vs_champion(net, champion, matches: int) -> dict:
    player = Quarto_unified_bot(model=net, deterministic=False, temperature=TEMPERATURE)
    _, r1 = play_games(matches=matches // 2, player1=player, player2=champion,
                       verbose=False, save_match=False, mode_2x2=MODE_2X2,
                       PROGRESS_MESSAGE="")
    _, r2 = play_games(matches=matches // 2, player1=champion, player2=player,
                       verbose=False, save_match=False, mode_2x2=MODE_2X2,
                       PROGRESS_MESSAGE="")
    wins = r1["Player 1"] + r2["Player 2"]
    losses = r1["Player 2"] + r2["Player 1"]
    draws = r1["Tie"] + r2["Tie"]
    return {"wins": wins, "losses": losses, "draws": draws,
            "win_rate": (wins + 0.5 * draws) / (wins + losses + draws)}


def main():
    args = docopt(__doc__)
    every, matches, seed = int(args["--every"]), int(args["--matches"]), int(args["--seed"])
    os.chdir(ROOT)
    champion = Quarto_unified_bot(model_path=CHAMPION["path"],
                                  model_class=CHAMPION["model_class"],
                                  deterministic=False, temperature=TEMPERATURE)

    for exp in args["<exp>"]:
        out = sidecar_path(exp)
        out.parent.mkdir(parents=True, exist_ok=True)
        done = set()
        if out.exists():
            done = {json.loads(line)["epoch"] for line in out.open()}
        epochs = [e for e, _ in _list_checkpoints(exp) if e % every == 0 and e not in done]
        print(f"{exp}: {len(epochs)} checkpoints to evaluate ({len(done)} already done) → {out}")
        t0 = time.time()
        for epoch in epochs:
            net, cfg = load_checkpoint(exp, epoch=epoch)
            random.seed(seed + epoch)
            np.random.seed(seed + epoch)
            torch.manual_seed(seed + epoch)
            rec = {"epoch": epoch, "rival": CHAMPION["name"], "matches": matches,
                   "temperature": TEMPERATURE, "mode_2x2": MODE_2X2, "seed": seed + epoch,
                   "architecture": cfg["architecture"], **play_vs_champion(net, champion, matches)}
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  E{epoch:>6}  WR {rec['win_rate']:.3f}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
