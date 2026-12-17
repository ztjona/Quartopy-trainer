from utils.logger import logger

logger.info("Starting Importing...")

import torch
import torch.nn as nn
import torch.optim as optim
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from bot.CNN_bot import Quarto_bot
from bot.CNN_autoreg_bot import Quarto_bot as Quarto_autoreg_bot
from bot.CNN_unified_bot import Quarto_bot as Quarto_unified_bot
from models.CNN1 import QuartoCNN
from models.CNN_uncoupled import QuartoCNN as QuartoCNN_uncoupled
from models.CNN_unbound import QuartoCNN as QuartoCNN_unbound
from models.CNN_autoreg import (
    QuartoCNNAutoreg,
    QuartoCNNAutoregUnbound,
    QuartoCNNAutoregUnified,
    QuartoCNNAutoregUnifiedUnbound,
)
from models.CNN_autoreg_sa import (
    QuartoCNNAutoregUnifiedS1,
    QuartoCNNAutoregUnifiedS2,
    QuartoCNNAutoregUnifiedS4,
    QuartoCNNAutoregUnifiedS4Hot,
    QuartoCNNAutoregUnifiedS4HotTrap,
)
from QuartoRL import (
    gen_experience,
    run_contest,
    contest_2_win_rate,
    DQN_training_step,
    win_margin_aux_loss,
    hot_head_aux_loss,
    illegal_forfeit_aux_loss,
    trap_head_aux_loss,
    plot_win_rate,
    plot_loss,
    plot_grad_norm,
    plot_boards_comp,
    plot_Qv_progress,
    plot_Qv_horizon,
    SUMMARY_SUFFIX,
    append_record,
    build_checkpoint_record,
    build_final_record,
)
from tqdm.auto import tqdm
from pprint import pformat
import pickle
from colorama import init, Fore, Style
import socket
from os import path
import matplotlib.pyplot as plt

# ---- PARAMS ----
logger.info("Imports done.")

# STARTING_NET = "CHECKPOINTS\\Aa_replay(2)0226_NUM_EPOCHs_BUFFER_8\\20260227_1103-Aa_replay(2)0226_NUM_EPOCHs_BUFFER_8_E_5000.pt"
STARTING_NET = None  # Set to None to start with random weights
EXPERIMENT_NAME = "OA_unifiedAux"
CHECKPOINT_FOLDER = f"./CHECKPOINTS/{EXPERIMENT_NAME}/"
# Series root = the experiment family (everything before the "(idx)MMDD_..." tag
# appended by run_trains.py). JSONL summaries live alongside per-series notes
# under ./results/<series>/ — CHECKPOINTS/ stays binary-only.
SERIES_ROOT = EXPERIMENT_NAME.split("(", 1)[0] or EXPERIMENT_NAME
RESULTS_FOLDER = f"./results/{SERIES_ROOT}/"
# TRANSITION_SCHEMA options: "joint", "decoupled_autoreg", or "unified_autoreg"
# Architecture, bot, and schema must be changed together:
#   "joint"             → QuartoCNN / QuartoCNN_uncoupled / QuartoCNN_unbound  +  Quarto_bot
#   "decoupled_autoreg" → QuartoCNNAutoreg / QuartoCNNAutoregUnbound           +  Quarto_autoreg_bot
#   "unified_autoreg"   → QuartoCNNAutoregUnified / QuartoCNNAutoregUnifiedUnbound + Quarto_unified_bot
TRANSITION_SCHEMA = "unified_autoreg"
ARCHITECTURE = QuartoCNNAutoregUnified
PLAYER_BOT_CLASS = Quarto_unified_bot
# ARCHITECTURE = QuartoCNNAutoreg                  # ← use with decoupled_autoreg
# PLAYER_BOT_CLASS = Quarto_autoreg_bot             # ← use with decoupled_autoreg
# ARCHITECTURE = QuartoCNNAutoregUnified            # ← use with unified_autoreg (tanh)
# ARCHITECTURE = QuartoCNNAutoregUnifiedUnbound     # ← use with unified_autoreg (no tanh)
# PLAYER_BOT_CLASS = Quarto_unified_bot              # ← use with unified_autoreg
# ARCHITECTURE = QuartoCNN                          # ← other joint alternatives
# ARCHITECTURE = QuartoCNN_unbound

# Used when TRANSITION_SCHEMA = "decoupled_autoreg" or "unified_autoreg".
#   "td_place_mc_select"      -> place uses TD/Bellman, select uses Monte Carlo return
#   "mc_both"                 -> both phases use Monte Carlo return
#   "td_place_minimax_select" -> place TD/Bellman, select supervised by minimax oracle
#                                (T-series — see USE_MINIMAX_SELECT_TARGET below)
DECOUPLED_TARGET_STYLE = "td_place_mc_select"  # Options: "td_place_mc_select", "mc_both"

# ---- T-series flag: minimax-oracle distillation on the SELECT head ----
# When True, every SELECT transition captured during gen_experience is
# labelled with per-piece minimax scores (depth MINIMAX_SELECT_DEPTH). The
# scores are frozen in the buffer at capture time — the policy of that moment.
# The Q_select loss switches to masked SmoothL1 on the full 16-d Q_select
# vector against the oracle's per-piece target (illegal pieces masked out).
# Q_place training is unchanged.
#
# When True, this overrides DECOUPLED_TARGET_STYLE to "td_place_minimax_select"
# at the bottom of this block.
USE_MINIMAX_SELECT_TARGET = False
MINIMAX_SELECT_DEPTH = 2  # Used only when USE_MINIMAX_SELECT_TARGET is True.

# ---- Ve-series knob: oracle ablation ----
# When set to a positive integer K, the SELECT_ORACLE is disabled (set to None)
# at the top of epoch K, AND DECOUPLED_TARGET_STYLE is switched to
# "td_place_mc_select" for the rest of training. This lets us probe whether
# the oracle's effect on Q_select persists without continued supervision.
# Default None = no-op (oracle stays on for the whole run).
# Only meaningful when USE_MINIMAX_SELECT_TARGET=True.
MINIMAX_DISABLE_AFTER_EPOCH = None

# ---- D1 in-loop diagnostic (forward-queue #1, 2026-05-24) ----
# Run analysis.qselect_diagnostics.position_structure inline at every
# checkpoint event so safe_piece_recall / forcing_loss_bottom_recall ship
# in the per-checkpoint JSONL record. The match-outcome-conditioned
# Q_select Δ has been confirmed uninformative (see Research-status.md
# Open Problem). D1 is the replacement select-side gate. Auto-disabled
# on non-unified_autoreg schemas (sample_states uses Quarto_unified_bot).
# Cost: ~10s per checkpoint at the default n_states=200 (negligible vs
# training step time).
COMPUTE_D1_INLINE = True
D1_N_STATES = 200
D1_ORACLE_DEPTH = 2
D1_SEED = 1234

if USE_MINIMAX_SELECT_TARGET:
    DECOUPLED_TARGET_STYLE = "td_place_minimax_select"
    from bot.minimax_bot import MinimaxBot

    SELECT_ORACLE = MinimaxBot(depth=MINIMAX_SELECT_DEPTH)
    logger.info(
        f"T-series: minimax-oracle select target ENABLED (depth={MINIMAX_SELECT_DEPTH})"
    )
    if MINIMAX_DISABLE_AFTER_EPOCH is not None:
        logger.info(
            f"Ve-series: oracle will be DISABLED at epoch {MINIMAX_DISABLE_AFTER_EPOCH}"
        )
else:
    SELECT_ORACLE = None


def estimate_steps_per_match(n_last_states: int, transition_schema: str) -> int:
    # Both autoreg schemas store one row per action phase, so the per-match
    # transition count is the same.
    if transition_schema in ("decoupled_autoreg", "unified_autoreg"):
        return max(1, 2 * n_last_states - 1)
    return n_last_states


LOSS_APPROACH = "mc_select"  # Joint-schema only; decoupled_autoreg uses DECOUPLED_TARGET_STYLE
REWARD_FUNCTION = "final"  # "final", "propagate", "discount"

# if True, experience is generated at the beginning of each epoch
# if False, experience is generated only at the first epoch and reused for the rest of epochs
GEN_EXPERIENCE_BY_EPOCH = True
# GEN_EXPERIENCE_BY_EPOCH = False

N_MATCHES_EVAL = 30  # number of matches to evaluate the bot at the end of each epoch for the selected BASELINES

BATCH_SIZE = 32
# When True, checks for winning in 2x2 squares. False, only in rows, columns and diagonals.
mode_2x2 = True

# every epoch experience is generated with a new bot instance, models are saved at the end of each epoch
EPOCHS = 5_000

# number of last states to consider in the experience generation at the beginning of training
N_LAST_STATES_INIT = 4  # Constant N (no curriculum). N=4 supplies winner-select samples (see series-M.md).
# number of last states to consider in the experience generation at the end of training. -1 means all states
N_LAST_STATES_FINAL = N_LAST_STATES_INIT  # No curriculum, constant

MATCHES_PER_EPOCH = 32  # number self-play matches per epoch
NUM_EPOCHs_BUFFER = 8  # number of epochs to keep in the replay buffer, if GEN_EXPERIENCE_BY_EPOCH is True. If False, this parameter is ignored and only the experience of the first epoch is kept in the buffer.

# Fraction of each training batch that comes from end-game-only experience (n_last_states=2).
# This anchors the model on states it already knows, preventing catastrophic forgetting
# during curriculum expansion. 0.0 disables the endgame buffer.
ENDGAME_FRACTION = 0.5  # ME(2) anchor recipe: 50% of each batch from N_LAST_STATES_ENDGAME-only experience
N_LAST_STATES_ENDGAME = 2  # must match pre-trained model's training distribution

# movs per match * #_matches per epoch (max 16, but avg less)
STEPS_PER_EPOCH = (
    estimate_steps_per_match(N_LAST_STATES_FINAL, TRANSITION_SCHEMA) * MATCHES_PER_EPOCH
)

if GEN_EXPERIENCE_BY_EPOCH:
    # EPOCHs x STEPS_PER_EPOCH
    # N epochs (DATA from the last)
    REPLAY_SIZE = NUM_EPOCHs_BUFFER * STEPS_PER_EPOCH
else:
    # only STEPS_PER_EPOCH, DATA from the first epoch
    REPLAY_SIZE = STEPS_PER_EPOCH

# update target network every N gradient updates (soft update with TAU)
TARGET_UPDATE_FREQ = 3  # every 3 gradient steps


# temperature for exploration, higher values lead to more exploration
TEMPERATURE_EXPLORE = 2  # view test of temperature

# temperature for exploitation, lower values lead to more exploitation
TEMPERATURE_EXPLOIT = 0.1

FREQ_EPOCH_SAVING = 1000  # save model, figures every n epochs
CHECKPOINT_FREQ = 50  # save model weights every n epochs; final epoch is always saved

# ---- Vc: live competence audit (Tests A + B from analysis/competence_audit) ----
# Every K epochs run cheap Test-A (winning placement) and Test-B (losing-piece
# avoidance) on a fixed held-out state sample. Only active for unified_autoreg.
LIVE_AUDIT_ENABLED = True
LIVE_AUDIT_EVERY_K_EPOCHS = 50
LIVE_AUDIT_N_STATES = 200
LIVE_AUDIT_SEED = 42


# Plots are shown every epoch until this number of epochs. After that, only every
# FREQ_EPOCH_PLOT_SHOW epochs. At the end, all plots are shown again.
FREQ_EPOCH_PLOT_SHOW = 100_000  # efectivelty disable

# in iters if >= N_ITERS show epoch lines in loss plot
SMOOTHING_WINDOW = 10

# Q-value plotting configuration
Q_PLOT_TYPE = "hist"  # Options: "time_series" or "hist"

# ###########################
MAX_GRAD_NORM = 1.0
LR = 7e-4  # match Aa_replay(2)
LR_F = LR  # not change in LR
TAU = 0.01  # match Aa_replay(2)
# TAU = 0.005
GAMMA = 0.99

# Per-head loss weights. Effective only for schemas that produce a (q_place, q_select)
# pair of losses (decoupled_autoreg, unified_autoreg, and joint with
# LOSS_APPROACH in {"separate_bellman", "mc_select"}). Combined loss is
#   L = (ALPHA_PLACE * L_place + ALPHA_SELECT * L_select) / (ALPHA_PLACE + ALPHA_SELECT)
# A (1.0, 1.0) ratio reproduces the historical `mean` aggregation.
LOSS_ALPHA_PLACE = 1.0
LOSS_ALPHA_SELECT = 1.0

# ###########################
# X-series competence levers (default OFF — see docs/diary/series-X.md and
# analysis/competence_audit/REPORT.md). Each adds an auxiliary *ranking* hinge
# (no Q-value-scale coupling) computed in-loop against a frozen 1-ply target
# baked into the replay buffer by gen_experience. unified_autoreg only.
#   X(1) place-win : argmax Q_place should land on an immediate winning cell.
#   X(3) sel-margin: argmax Q_select should avoid hot pieces (safe ranks above
#                    hot by >= WIN_MARGIN).
# (X(2) deeper oracle is just MINIMAX_SELECT_DEPTH=3 — no flag here.)
LAMBDA_PLACE_WIN = 0.0   # weight on the place-win hinge (X1). 0 = off.
LAMBDA_SEL_MARGIN = 0.0  # weight on the select-margin hinge (X3). 0 = off.
LAMBDA_HOT = 0.0         # weight on the aux hot-piece BCE head (stage A). 0 = off.
                         # Requires a model with a hot head (QuartoCNNAutoregUnifiedS4Hot).
WIN_MARGIN = 0.5         # hinge margin (Q-units) for both terms.
# Only compute the (costly) 1-ply masks in gen_experience when the matching
# lever is active; otherwise the buffer keys are emitted as zeros (no-op).
# target_hot_piece is shared by the select-margin hinge (X3) and the aux hot head.
EMIT_PLACE_WIN = LAMBDA_PLACE_WIN > 0.0
EMIT_HOT_MASK = (LAMBDA_SEL_MARGIN > 0.0) or (LAMBDA_HOT > 0.0)

# ###########################
# Z-series levers (default OFF — see docs/diary/2026-09-13_z-legality-trap-proposal.md).
#   L (legality): forfeit target Q(s, illegal a) -> -1 on the row's own head.
#   T (trap head): aux BCE on the depth-3 trap label (placing here leaves every
#                  remaining give hot). Requires QuartoCNNAutoregUnifiedS4HotTrap.
# Both are strict no-ops at 0.0 (no forward pass, no RNG), so λ=0 reproduces
# the Yb runs bit-for-bit.
LAMBDA_ILLEGAL = 0.0
LAMBDA_TRAP = 0.0
EMIT_TRAP_MASK = LAMBDA_TRAP > 0.0

# ###########################
# The bot at the end of each epoch will be evaluated against a limited number of rivals known as BASELINES.
BASELINES = [
    {
        "path": "CHECKPOINTS//LOSS_APPROACHs_1212-2_only_select//20251212_2206-LOSS_APPROACHs_1212-2_only_select_E_1034.pt",
        "name": "bot_loss-BT",
        "bot": Quarto_bot,
        "params": {
            "deterministic": False,
            "temperature": 0.1,
            "model_class": QuartoCNN_uncoupled,
        },
    },
    {
        "path": "CHECKPOINTS//EXP_id03//20250922_1247-EXP_id03_epoch_0000.pt",
        "name": "bot_random",
        "bot": Quarto_bot,
        "params": {
            "deterministic": False,
            "temperature": 0.1,
            "model_class": QuartoCNN,
        },
    },
]

# The champion as an extra per-epoch rival. bot_loss-BT is saturated (~95%) and
# hides regressions the punisher autopsy shows (Zb_trap: −0.5 pp vs BT, +43%
# punisher losses). It stays in BASELINES only so the training RNG stream — and
# hence bit-equality with the Yb controls — is unchanged; this contest runs with
# every RNG saved and restored around it. None disables it.
CHAMPION_RIVAL: dict | None = {
    "path": "CHECKPOINTS/Yb_hotChamp(3)0612_HOT_1.0_seedB/20260614_2031-Yb_hotChamp(3)0612_HOT_1.0_seedB_E_10000.pt",
    "name": "champYb",
    "bot": Quarto_unified_bot,
    "params": {
        "deterministic": False,
        "temperature": 0.1,
        "model_class": QuartoCNNAutoregUnifiedS4Hot,
    },
}
N_MATCHES_EVAL_CHAMPION = 30

# ###########################
logger.info(f"PC name: {socket.gethostname()}")
logger.info(f"Experiment name:\t{EXPERIMENT_NAME}")
logger.info(
    f"Train conf.:\t{EPOCHS=}, {BATCH_SIZE=}, {LR=}, {LR_F=}, {GAMMA=}, {TAU=}, {MAX_GRAD_NORM=}"
)
logger.info(f"Exp. gen.:\t{MATCHES_PER_EPOCH=}, {STEPS_PER_EPOCH=}, {REPLAY_SIZE=}")
logger.info(f"Network updates:\tFull buffer sweep each epoch, {TARGET_UPDATE_FREQ=}")
logger.info(f"Exploration:\t{TEMPERATURE_EXPLORE=}, {TEMPERATURE_EXPLOIT=}")
logger.info(f"N_LAST_STATES:\tINIT={N_LAST_STATES_INIT}, FINAL={N_LAST_STATES_FINAL}")
logger.info(f"Checkpointing:\t{CHECKPOINT_FREQ=}, {FREQ_EPOCH_SAVING=}")
logger.info(
    f"ENDGAME_FRACTION={ENDGAME_FRACTION}, N_LAST_STATES_ENDGAME={N_LAST_STATES_ENDGAME}"
)
logger.info(f"LOSS_APPROACH={LOSS_APPROACH}")
logger.info(
    f"LOSS_ALPHA_PLACE={LOSS_ALPHA_PLACE}, LOSS_ALPHA_SELECT={LOSS_ALPHA_SELECT}"
)
logger.info(f"REWARD_FUNCTION={REWARD_FUNCTION}")
logger.info(f"TRANSITION_SCHEMA={TRANSITION_SCHEMA}")
logger.info(f"DECOUPLED_TARGET_STYLE={DECOUPLED_TARGET_STYLE}")
logger.info(
    f"USE_MINIMAX_SELECT_TARGET={USE_MINIMAX_SELECT_TARGET}, "
    f"MINIMAX_SELECT_DEPTH={MINIMAX_SELECT_DEPTH}"
)
logger.info(
    f"X-levers: LAMBDA_PLACE_WIN={LAMBDA_PLACE_WIN}, "
    f"LAMBDA_SEL_MARGIN={LAMBDA_SEL_MARGIN}, LAMBDA_HOT={LAMBDA_HOT}, "
    f"WIN_MARGIN={WIN_MARGIN} "
    f"(EMIT_PLACE_WIN={EMIT_PLACE_WIN}, EMIT_HOT_MASK={EMIT_HOT_MASK})"
)
logger.info(
    f"Z-levers: LAMBDA_ILLEGAL={LAMBDA_ILLEGAL}, LAMBDA_TRAP={LAMBDA_TRAP} "
    f"(EMIT_TRAP_MASK={EMIT_TRAP_MASK})"
)

# ###########################
# Unpack baselines into rivals for evaluation
# limit the number of rivals for evaluation, -1 means no limit
RIVALS_IN_TOURNAMENT = -1
RIVALS_NAMEs = [b["name"] for b in BASELINES]
RIVALS_PATHs = [b["path"] for b in BASELINES]
RIVALS_CLASS = [b["bot"] for b in BASELINES]
RIVALS_PARAMs = [b["params"] for b in BASELINES]

win_rate: dict[str | int, list[float]] = {}  # list of win rates of epochs by rival
q_values_history: dict[str, list] = {
    "q_place": [],
    "q_select": [],
    "rewards": [],  # Kept for backward compatibility with older viewers.
    "outcome": [],  # Player-perspective winner/loser label for plotting.
    "steps_to_terminal": [],  # Horizon metadata for Q-value horizon plots.
}  # Track Q-values over epochs

# ###########################
SEED = 5  # training RNG seed — sweepable (run_trains.py Yb seed-robustness arm)
torch.manual_seed(SEED)

# Setup device - use CUDA if available, otherwise CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")

policy_net = ARCHITECTURE()
target_net = ARCHITECTURE()
logger.info(f"Architecture: {policy_net.name}")
if LAMBDA_TRAP > 0.0 and not hasattr(policy_net, "trap_logits"):
    raise ValueError(
        "LAMBDA_TRAP > 0 requires a model with a trap head "
        f"(QuartoCNNAutoregUnifiedS4HotTrap); got {policy_net.name}."
    )

# Move models to device
policy_net.to(device)
target_net.to(device)
logger.info(f"Models moved to {device}")

# Load starting checkpoint if provided
if STARTING_NET is not None:
    logger.info(f"Loading starting checkpoint from: {STARTING_NET}")
    try:
        policy_net.load_state_dict(
            torch.load(STARTING_NET, map_location=device, weights_only=True)
        )
        logger.info("Successfully loaded starting checkpoint")
    except FileNotFoundError:
        logger.error(f"Checkpoint file not found: {STARTING_NET}")
        raise
    except Exception as e:
        logger.error(f"Error loading checkpoint: {e}")
        raise
else:
    logger.info("Starting with random weights (no checkpoint provided)")

# Set target net weights to policy net weights
target_net.load_state_dict(policy_net.state_dict())

CKPT_NAME_GEN = lambda epoch: f"{EXPERIMENT_NAME}_E_{epoch:04d}"
policy_net.export_model(CKPT_NAME_GEN(0), CHECKPOINT_FOLDER)


def _write_run_meta() -> str:
    """Provenance next to the checkpoints: config, seed, code/library versions,
    loss weights and an explicit legality-masking record (Z0-f). Touches no
    torch RNG."""
    import json as _json
    import subprocess as _sp
    from importlib import metadata as _md

    def _jsonable(v):
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        if isinstance(v, type):
            return v.__name__
        if isinstance(v, (list, tuple)):
            return [_jsonable(x) for x in v]
        if isinstance(v, dict):
            return {str(k): _jsonable(x) for k, x in v.items()}
        return repr(v)

    def _version(pkg):
        try:
            return _md.version(pkg)
        except Exception:
            return None

    try:
        commit = _sp.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            _sp.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except Exception:
        commit, dirty = None, None

    meta = {
        "experiment": EXPERIMENT_NAME,
        "seed": SEED,
        "epochs": EPOCHS,
        "architecture": policy_net.name,
        "architecture_class": ARCHITECTURE.__name__,
        "git_commit": commit,
        "git_dirty_tracked_files": dirty,
        "versions": {
            "torch": torch.__version__,
            "quartopy": _version("quartopy"),
            "torchrl": _version("torchrl"),
            "tensordict": _version("tensordict"),
        },
        "loss_terms": {
            "DECOUPLED_TARGET_STYLE": DECOUPLED_TARGET_STYLE,
            "MINIMAX_SELECT_DEPTH": MINIMAX_SELECT_DEPTH,
            "LOSS_ALPHA_PLACE": LOSS_ALPHA_PLACE,
            "LOSS_ALPHA_SELECT": LOSS_ALPHA_SELECT,
            "LAMBDA_PLACE_WIN": LAMBDA_PLACE_WIN,
            "LAMBDA_SEL_MARGIN": LAMBDA_SEL_MARGIN,
            "LAMBDA_HOT": LAMBDA_HOT,
            "LAMBDA_ILLEGAL": LAMBDA_ILLEGAL,
            "LAMBDA_TRAP": LAMBDA_TRAP,
        },
        "legal_masking": {
            "td_target_max_over_legal": True,
            "select_oracle_loss_legal_mask": True,
            "hot_loss_legal_mask": True,
            "place_win_hinge_legal_only": True,
            "trap_loss_legal_mask": True,
            "illegal_forfeit_weight": LAMBDA_ILLEGAL,
            "inference_bot_filters_illegal": True,
        },
        "config": {
            k: _jsonable(v)
            for k, v in globals().items()
            if k.isupper() and not k.startswith("_")
        },
    }
    meta_path = path.join(CHECKPOINT_FOLDER, f"{EXPERIMENT_NAME}.meta.json")
    with open(meta_path, "w") as _f:
        _json.dump(meta, _f, indent=2)
    return meta_path


logger.info(f"Run metadata written to {_write_run_meta()}")

# ###########################
replay_buffer = ReplayBuffer(
    storage=LazyTensorStorage(max_size=REPLAY_SIZE),
    sampler=SamplerWithoutReplacement(),
)

# Endgame replay buffer: keeps end-game-only experience to anchor Q-values
ENDGAME_REPLAY_SIZE = (
    NUM_EPOCHs_BUFFER
    * estimate_steps_per_match(N_LAST_STATES_ENDGAME, TRANSITION_SCHEMA)
    * MATCHES_PER_EPOCH
)
endgame_replay_buffer = ReplayBuffer(
    storage=LazyTensorStorage(max_size=ENDGAME_REPLAY_SIZE),
    sampler=SamplerWithoutReplacement(),
)

# ###########################
optimizer = optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=LR_F)

# The Huber loss acts like the mean squared error when the error is small, but like the mean absolute error when the error is large - this makes it more robust to outliers when the estimates of Q are very noisy.
loss_fcn = nn.SmoothL1Loss()

epochs_results = []  # to store the results of each epoch
loss_data: dict[str, list[float | int]] = {
    "loss_values": [],
    "loss_place_values": [],  # SmoothL1(q_place, target_place), unweighted (NaN if absent this step)
    "loss_select_values": [],  # SmoothL1(q_select, target_select), unweighted (NaN if absent this step)
    "loss_hot_values": [],  # LAMBDA_HOT * BCE(hot_logits, target_hot_piece), weighted (NaN if off this step)
    "loss_illegal_values": [],  # LAMBDA_ILLEGAL * SmoothL1(q_illegal, -1), weighted (NaN if off)
    "loss_trap_values": [],  # LAMBDA_TRAP * BCE(trap_logits, target_trap_cell), weighted (NaN if off)
    "epoch_values": [],  # iter value at the end of each epoch
}  # to track loss values during training
grad_norm_data: dict[str, list[float | int]] = {
    "grad_norm_values": [],  # pre-clip total grad norm per training step
    "grad_norm_fc2_place": [],  # post-backward L2 norm of fc2_place.* gradients (NaN if absent)
    "grad_norm_fc2_select": [],  # post-backward L2 norm of fc2_select.* gradients (NaN if absent)
    "epoch_values": [],  # iter value at the end of each epoch (parallel to loss_data)
}
# ###########################
init(autoreset=True)  # COLORAMA

logger.info("Hyperparameters loaded.")

# ---- Vc: pre-sample live-audit states once, with a fixed seed ----
# Tests A and B from analysis/competence_audit/audit.py; cheap probes of
# Q_place (winning placement) and Q_select (losing-piece avoidance).
# Only the unified_autoreg schema is supported by the audit helpers.
live_audit_place_states: list = []
live_audit_select_states: list = []
live_audit_jsonl_path: str | None = None
if LIVE_AUDIT_ENABLED and TRANSITION_SCHEMA == "unified_autoreg":
    try:
        import sys as _sys
        import random as _random
        import numpy as _np

        # Generated sweep scripts live in train_scripts/, one level below the
        # repo root; resolving from __file__ alone silently disabled this audit
        # for every run_trains.py run up to the Y-series.
        _audit_root = path.dirname(path.abspath(__file__))
        if path.basename(_audit_root) == "train_scripts":
            _audit_root = path.dirname(_audit_root)
        _audit_dir = path.join(_audit_root, "analysis", "competence_audit")
        if _audit_dir not in _sys.path:
            _sys.path.insert(0, _audit_dir)
        from audit import sample_states as _audit_sample_states  # type: ignore
        from audit import run_tests_abc as _audit_run_tests_abc  # type: ignore
        from audit import run_tests_fg as _audit_run_tests_fg  # type: ignore

        logger.info(
            f"Vc: sampling {LIVE_AUDIT_N_STATES} held-out audit states "
            f"(seed={LIVE_AUDIT_SEED})…"
        )
        # sample_states reseeds torch/numpy with LIVE_AUDIT_SEED. Restore every
        # RNG afterwards so enabling the audit cannot change the training
        # trajectory (λ=0 runs must stay bit-identical to the Yb runs, which
        # trained with this audit disabled).
        _rng_snapshot = (torch.get_rng_state(), _np.random.get_state(), _random.getstate())
        try:
            live_audit_place_states, live_audit_select_states = _audit_sample_states(
                policy_net,
                n_states=LIVE_AUDIT_N_STATES,
                mode_2x2=mode_2x2,
                n_last_states=N_LAST_STATES_INIT,
                temperature=TEMPERATURE_EXPLORE,
                seed=LIVE_AUDIT_SEED,
            )
        finally:
            torch.set_rng_state(_rng_snapshot[0])
            _np.random.set_state(_rng_snapshot[1])
            _random.setstate(_rng_snapshot[2])
        live_audit_jsonl_path = path.join(
            RESULTS_FOLDER, f"{EXPERIMENT_NAME}.live_audit.jsonl"
        )
        logger.info(
            f"Vc: live audit ENABLED — PLACE={len(live_audit_place_states)} "
            f"SELECT={len(live_audit_select_states)} states, every "
            f"{LIVE_AUDIT_EVERY_K_EPOCHS} epochs → {live_audit_jsonl_path}"
        )
    except Exception as _exc:
        logger.warning(f"Vc: live audit DISABLED — failed to initialise: {_exc}")
        live_audit_place_states = []
        live_audit_select_states = []
elif LIVE_AUDIT_ENABLED:
    logger.info(
        f"Vc: live audit skipped — only supported for unified_autoreg "
        f"(current schema: {TRANSITION_SCHEMA})"
    )


def _run_live_audit(epoch_1based: int) -> None:
    """Run Tests A+B on the held-out sample and append a JSONL record."""
    if not live_audit_place_states or live_audit_jsonl_path is None:
        return
    try:
        _was_training = policy_net.training
        policy_net.eval()
        ab_record = _audit_run_tests_abc(
            policy_net,
            live_audit_place_states,
            live_audit_select_states,
        )
        # Z-series: raw illegal top-1 (F) and depth-3 trap avoidance (G).
        # Eval-mode forwards only — no RNG, safe for bit-exact λ=0 reuse.
        fg_record = _audit_run_tests_fg(
            policy_net,
            live_audit_place_states,
            live_audit_select_states,
            mode_2x2=mode_2x2,
        )
        if _was_training:
            policy_net.train()
        out = {
            "epoch": epoch_1based,
            "n_place_states": len(live_audit_place_states),
            "n_select_states": len(live_audit_select_states),
            "test_A_winning_placement": ab_record.get("test_A_winning_placement"),
            "test_B_losing_piece_avoidance": ab_record.get(
                "test_B_losing_piece_avoidance"
            ),
            "test_F_raw_illegal_top1": fg_record.get("test_F_raw_illegal_top1"),
            "test_G_trap_avoidance": fg_record.get("test_G_trap_avoidance"),
        }
        import json as _json
        import os as _os
        # RESULTS_FOLDER is otherwise first created at the FREQ_EPOCH_SAVING
        # summary write, long after the first live audit.
        _os.makedirs(path.dirname(live_audit_jsonl_path), exist_ok=True)
        with open(live_audit_jsonl_path, "a") as _f:
            _f.write(_json.dumps(out) + "\n")
        _fmt3 = lambda v: "None" if v is None else f"{v:.3f}"
        a_acc = (out["test_A_winning_placement"] or {}).get("accuracy")
        b_acc = (out["test_B_losing_piece_avoidance"] or {}).get("accuracy")
        f_rec = out["test_F_raw_illegal_top1"] or {}
        f_place = (f_rec.get("place") or {}).get("rate")
        f_select = (f_rec.get("select") or {}).get("rate")
        g_trap = (out["test_G_trap_avoidance"] or {}).get("trap_rate")
        logger.info(
            f"Vc audit @ epoch {epoch_1based}: A={_fmt3(a_acc)}  B={_fmt3(b_acc)}  "
            f"F(place/select)={_fmt3(f_place)}/{_fmt3(f_select)}  G(trap)={_fmt3(g_trap)}"
        )
    except Exception as _exc:
        logger.warning(f"Vc audit @ epoch {epoch_1based} failed: {_exc}")


logger.info("Starting training...")

# -------------------------- TRAINING LOOP ---------------------------
step_i = -1  # counter of training steps
# Outer loop over epochs
for e in tqdm(
    range(EPOCHS), desc=f"{Fore.GREEN}Epochs{Style.RESET_ALL}", position=0, leave=True
):
    # ---- Ve: oracle ablation hook ----
    # Disable the minimax oracle at the configured epoch and switch the
    # select target to MC outcome supervision. Buffer rolls over naturally
    # (NUM_EPOCHs_BUFFER epochs) — no need to flush.
    if (
        USE_MINIMAX_SELECT_TARGET
        and MINIMAX_DISABLE_AFTER_EPOCH is not None
        and SELECT_ORACLE is not None
        and e >= MINIMAX_DISABLE_AFTER_EPOCH
    ):
        logger.info(
            f"Ve: disabling minimax oracle at epoch {e} "
            f"(MINIMAX_DISABLE_AFTER_EPOCH={MINIMAX_DISABLE_AFTER_EPOCH}). "
            "Switching DECOUPLED_TARGET_STYLE → 'td_place_mc_select'."
        )
        SELECT_ORACLE = None
        DECOUPLED_TARGET_STYLE = "td_place_mc_select"

    # load models
    p1 = PLAYER_BOT_CLASS(
        model=policy_net, deterministic=False, temperature=TEMPERATURE_EXPLORE
    )
    p2 = PLAYER_BOT_CLASS(
        model=policy_net, deterministic=False, temperature=TEMPERATURE_EXPLORE
    )  # self play

    logger.debug(f"Using temperatures: p1={p1.TEMPERATURE}, p2={p2.TEMPERATURE}")

    # Linearly interpolate n_last_states from N_LAST_STATES_INIT to N_LAST_STATES_FINAL over EPOCHS
    n_last_states = round(
        N_LAST_STATES_INIT
        + (N_LAST_STATES_FINAL - N_LAST_STATES_INIT) * (e / (EPOCHS - 1))
    )
    logger.info(f"Using n_last_states={n_last_states} for epoch {e + 1}")

    # if e == 0:
    #     _MATCHES_PER_EPOCH = MATCHES_PER_EPOCH
    #     MATCHES_PER_EPOCH =
    # elif e == 1:
    #     MATCHES_PER_EPOCH = _MATCHES_PER_EPOCH

    if GEN_EXPERIENCE_BY_EPOCH or e == 0:
        logger.info("Generating experience for epoch %d", e + 1)

        # ---- GENERATE EXPERIENCE by SELF-PLAY----
        exp, boards = gen_experience(
            p1_bot=p1,
            p2_bot=p2,
            n_last_states=n_last_states,
            number_of_matches=MATCHES_PER_EPOCH,
            mode_2x2=mode_2x2,
            REWARD_FUNCTION_TYPE=REWARD_FUNCTION,
            TRANSITION_SCHEMA=TRANSITION_SCHEMA,
            PROGRESS_MESSAGE=f"{Fore.YELLOW}Generating experience for epoch {e + 1}{Style.RESET_ALL}",
            COLLECT_BOARDS=True,
            select_oracle=SELECT_ORACLE,
            emit_place_win=EMIT_PLACE_WIN,
            emit_hot_mask=EMIT_HOT_MASK,
            emit_trap_mask=EMIT_TRAP_MASK,
        )

        # ---- GENERATE ENDGAME EXPERIENCE (anchoring) ----
        if ENDGAME_FRACTION > 0:
            endgame_exp = gen_experience(
                p1_bot=p1,
                p2_bot=p2,
                n_last_states=N_LAST_STATES_ENDGAME,
                number_of_matches=MATCHES_PER_EPOCH,
                mode_2x2=mode_2x2,
                REWARD_FUNCTION_TYPE=REWARD_FUNCTION,
                TRANSITION_SCHEMA=TRANSITION_SCHEMA,
                PROGRESS_MESSAGE=f"{Fore.CYAN}Generating endgame experience for epoch {e + 1}{Style.RESET_ALL}",
                COLLECT_BOARDS=False,
                select_oracle=SELECT_ORACLE,
                emit_place_win=EMIT_PLACE_WIN,
                emit_hot_mask=EMIT_HOT_MASK,
                emit_trap_mask=EMIT_TRAP_MASK,
            )
            endgame_replay_buffer.extend(endgame_exp)  # type: ignore
    else:
        replay_buffer.empty()
        logger.info(f"Reusing same previous experience for epoch {e + 1}")

    replay_buffer.extend(exp)  # type: ignore

    iter_per_epoch = max(len(replay_buffer) // BATCH_SIZE, 1)  # full sweep of buffer
    logger.info(
        f"Training during epoch {e} with {len(replay_buffer)} experiences, {iter_per_epoch} iterations."
    )
    for i in range(iter_per_epoch):
        # ---- SAMPLE BATCH FROM REPLAY BUFFER ----
        if ENDGAME_FRACTION > 0 and len(endgame_replay_buffer) > 0:
            endgame_size = max(1, round(BATCH_SIZE * ENDGAME_FRACTION))
            curriculum_size = BATCH_SIZE - endgame_size
            # Sample from both buffers and concatenate
            endgame_batch = endgame_replay_buffer.sample(
                min(endgame_size, len(endgame_replay_buffer))
            )
            curriculum_batch = replay_buffer.sample(
                min(curriculum_size, len(replay_buffer))
            )
            exp_batch = torch.cat([curriculum_batch, endgame_batch], dim=0)
        else:
            exp_batch = replay_buffer.sample(BATCH_SIZE)

        if exp_batch.shape[0] < BATCH_SIZE:
            logger.warning(
                f"Not enough data to sample a full batch. Expected {BATCH_SIZE}, got {exp_batch.shape[0]}"
            )
            break
        step_i += 1
        # ---- TRAINING STEP ----
        dqn_result = DQN_training_step(
            policy_net=policy_net,
            target_net=target_net,
            exp_batch=exp_batch,  # type: ignore
            GAMMA=GAMMA,
            LOSS_APPROACH=LOSS_APPROACH,
            TRANSITION_SCHEMA=TRANSITION_SCHEMA,
            DECOUPLED_TARGET_STYLE=DECOUPLED_TARGET_STYLE,
        )
        if TRANSITION_SCHEMA in ("decoupled_autoreg", "unified_autoreg"):
            # Minimax-select target style returns a 5-tuple with a (n_sel, 16)
            # legality mask; all other styles return the original 4-tuple.
            if isinstance(dqn_result, tuple) and len(dqn_result) == 5:
                q_place, target_place, q_select, target_select, sel_mask = dqn_result  # type: ignore
            else:
                q_place, target_place, q_select, target_select = dqn_result  # type: ignore
                sel_mask = None
            L_place = (
                loss_fcn(q_place, target_place)
                if q_place.numel() > 0
                else None
            )
            if sel_mask is not None:
                # Masked SmoothL1 on the full 16-d Q_select vector against the
                # oracle target. Illegal pieces (mask=0) contribute zero loss.
                if q_select.numel() > 0 and sel_mask.sum() > 0:
                    diff = q_select - target_select
                    abs_diff = diff.abs()
                    l1_elt = torch.where(
                        abs_diff < 1.0, 0.5 * diff.pow(2), abs_diff - 0.5
                    )
                    L_select = (l1_elt * sel_mask).sum() / sel_mask.sum().clamp_min(1.0)
                else:
                    L_select = None
            else:
                L_select = (
                    loss_fcn(q_select, target_select)
                    if q_select.numel() > 0
                    else None
                )
            if L_place is None and L_select is None:
                raise ValueError(
                    "Per-phase batch produced no active place/select samples."
                )
            w_p = LOSS_ALPHA_PLACE if L_place is not None else 0.0
            w_s = LOSS_ALPHA_SELECT if L_select is not None else 0.0
            denom = w_p + w_s
            term_p = w_p * L_place if L_place is not None else 0.0
            term_s = w_s * L_select if L_select is not None else 0.0
            loss = (term_p + term_s) / denom
        elif LOSS_APPROACH in ("separate_bellman", "mc_select"):
            # Per-head losses: separate_bellman → Bellman targets both heads;
            # mc_select → Bellman for Q_place, Monte Carlo return for Q_select.
            q_place, target_place, q_select, target_select = dqn_result  # type: ignore
            L_place = loss_fcn(q_place, target_place)
            L_select = loss_fcn(q_select, target_select)
            denom = LOSS_ALPHA_PLACE + LOSS_ALPHA_SELECT
            loss = (
                LOSS_ALPHA_PLACE * L_place + LOSS_ALPHA_SELECT * L_select
            ) / denom
        else:
            state_action_values, expected_state_action_values = dqn_result  # type: ignore
            loss = loss_fcn(state_action_values, expected_state_action_values)
            L_place = None
            L_select = None

        # X-series competence levers (no-op unless a LAMBDA_* is > 0). Adds an
        # auxiliary ranking hinge on the policy net's own head outputs against
        # frozen 1-ply targets in the buffer; see win_margin_aux_loss.
        if LAMBDA_PLACE_WIN > 0.0 or LAMBDA_SEL_MARGIN > 0.0:
            loss = loss + win_margin_aux_loss(
                policy_net,
                exp_batch,  # type: ignore
                lambda_place_win=LAMBDA_PLACE_WIN,
                lambda_sel_margin=LAMBDA_SEL_MARGIN,
                margin=WIN_MARGIN,
            )

        # Stage-A aux hot-piece head: a dense per-piece BCE that forces the
        # shared trunk to encode select-safety (no-op unless LAMBDA_HOT > 0 and
        # the model has a hot head). Pure training-time scaffold — fc_hot is not
        # used at inference. See docs/diary/series-X.md.
        L_hot = None
        if LAMBDA_HOT > 0.0:
            L_hot = hot_head_aux_loss(
                policy_net,
                exp_batch,  # type: ignore
                lambda_hot=LAMBDA_HOT,
            )
            loss = loss + L_hot

        # Z-series levers (strict no-ops at λ=0: no forward pass, no RNG).
        # L: forfeit target on illegal slots; T: depth-3 trap BCE head.
        L_illegal = None
        if LAMBDA_ILLEGAL > 0.0:
            L_illegal = illegal_forfeit_aux_loss(
                policy_net,
                exp_batch,  # type: ignore
                lambda_illegal=LAMBDA_ILLEGAL,
            )
            loss = loss + L_illegal
        L_trap = None
        if LAMBDA_TRAP > 0.0:
            L_trap = trap_head_aux_loss(
                policy_net,
                exp_batch,  # type: ignore
                lambda_trap=LAMBDA_TRAP,
            )
            loss = loss + L_trap

        loss_data["loss_values"].append(loss.item())
        loss_data["loss_place_values"].append(
            float(L_place.item()) if L_place is not None else float("nan")
        )
        loss_data["loss_select_values"].append(
            float(L_select.item()) if L_select is not None else float("nan")
        )
        loss_data["loss_hot_values"].append(
            float(L_hot.item()) if L_hot is not None else float("nan")
        )
        loss_data["loss_illegal_values"].append(
            float(L_illegal.item()) if L_illegal is not None else float("nan")
        )
        loss_data["loss_trap_values"].append(
            float(L_trap.item()) if L_trap is not None else float("nan")
        )

        # Optimize the model
        optimizer.zero_grad()
        loss.backward()

        # Per-head grad norm diagnostic: L2 norm restricted to fc2_place.* and
        # fc2_select.* parameters. Reflects gradient flow into each head and is
        # the cheap proxy for "is the select head learning?". Computed pre-clip.
        def _head_grad_norm(prefix: str) -> float:
            sq = 0.0
            any_grad = False
            for name, p in policy_net.named_parameters():
                if not name.startswith(prefix):
                    continue
                if p.grad is None:
                    continue
                any_grad = True
                sq += float(p.grad.detach().pow(2).sum().item())
            return float(sq**0.5) if any_grad else float("nan")

        grad_norm_data["grad_norm_fc2_place"].append(_head_grad_norm("fc2_place"))
        grad_norm_data["grad_norm_fc2_select"].append(_head_grad_norm("fc2_select"))

        # Optimization: grad clipping and optimization step
        # this is not strictly mandatory but it's good practice to keep
        # your gradient norm bounded
        # clip_grad_value_ NOT USED!
        total_norm = torch.nn.utils.clip_grad_norm_(
            policy_net.parameters(), MAX_GRAD_NORM
        )
        grad_norm_data["grad_norm_values"].append(float(total_norm))
        if total_norm > MAX_GRAD_NORM:
            logger.warning(
                f"Gradient clipping activated! Total norm before clipping: {total_norm:.4f}"
            )
        optimizer.step()
        # optimizer.zero_grad() # in PPO

        # ----------- Update target network
        if (i + 1) % TARGET_UPDATE_FREQ == 0:  # +1 to not update at step 0
            target_net_state_dict = target_net.state_dict()
            policy_net_state_dict = policy_net.state_dict()
            for key in policy_net_state_dict:
                target_net_state_dict[key] = policy_net_state_dict[
                    key
                ] * TAU + target_net_state_dict[key] * (1 - TAU)
            target_net.load_state_dict(target_net_state_dict)
            target_net.eval()  # Ensure target network stays in eval mode

    # ------- END OF EPOCH -------
    q_place, q_select = p1.evaluate(exp)

    q_values_history["q_place"].append(
        q_place.detach().cpu().tolist() if hasattr(q_place, "detach") else q_place
    )
    q_values_history["q_select"].append(
        q_select.detach().cpu().tolist() if hasattr(q_select, "detach") else q_select
    )
    # Save rewards (only once, they're the same across epochs for the same exp batch)
    if len(q_values_history["rewards"]) == 0:
        reward = exp["reward"]
        q_values_history["rewards"].append(
            reward.detach().cpu().tolist() if hasattr(reward, "detach") else reward
        )
    # Store outcome and steps_to_terminal every epoch — exp regenerates each epoch so
    # epoch-0 labels would be stale for offline replot tools (view_qv.py etc.).
    outcome = exp["outcome"]
    q_values_history["outcome"].append(
        outcome.detach().cpu().tolist() if hasattr(outcome, "detach") else outcome
    )
    steps_to_terminal = exp["steps_to_terminal"]
    q_values_history["steps_to_terminal"].append(
        steps_to_terminal.detach().cpu().tolist()
        if hasattr(steps_to_terminal, "detach")
        else steps_to_terminal
    )

    loss_data["epoch_values"].append(step_i)
    grad_norm_data["epoch_values"].append(step_i)

    # We're also using a learning rate scheduler. Like the gradient clipping,
    # this is a nice-to-have but nothing necessary for PPO to work.
    scheduler.step()
    logger.info(f"Current learning rate: {scheduler.get_last_lr()[0]}")

    # ------- RUN CONTEST -----------
    # modify the bots to use different temperatures for exploration and exploitation
    # Ignore the last epoch, as it is the current model

    # Always False!
    # p1.DETERMINISTIC = False  # When True always repeat moves, is like only 1 game!
    # assert not p1.DETERMINISTIC, "p1 bot should be non-deterministic for evaluation"
    p1.TEMPERATURE = TEMPERATURE_EXPLOIT

    contest_results = run_contest(
        player=p1,
        rivals=RIVALS_PATHs,
        rival_class=RIVALS_CLASS,
        rival_options=RIVALS_PARAMs,
        rivals_clip=RIVALS_IN_TOURNAMENT,  # limit the number of rivals for evaluation, -1 means no limit
        rival_names=RIVALS_NAMEs,
        matches=N_MATCHES_EVAL,
        verbose=False,
        mode_2x2=mode_2x2,
        PROGRESS_MESSAGE=f"{Fore.MAGENTA}Running contest for epoch {e + 1}{Style.RESET_ALL}",
    )
    logger.info(f"Contest results after epoch {e + 1}")
    logger.info(contest_results)
    logger.info(pformat(contest_results))

    if CHAMPION_RIVAL is not None:
        import random as _random
        import numpy as _np

        _rng_snapshot = (torch.get_rng_state(), _np.random.get_state(), _random.getstate())
        try:
            contest_results.update(
                run_contest(
                    player=p1,
                    rivals=[CHAMPION_RIVAL["path"]],
                    rival_class=[CHAMPION_RIVAL["bot"]],
                    rival_options=[CHAMPION_RIVAL["params"]],
                    rival_names=[CHAMPION_RIVAL["name"]],
                    matches=N_MATCHES_EVAL_CHAMPION,
                    verbose=False,
                    mode_2x2=mode_2x2,
                    PROGRESS_MESSAGE=f"{Fore.MAGENTA}Contest vs champion, epoch {e + 1}{Style.RESET_ALL}",
                )
            )
        finally:
            torch.set_rng_state(_rng_snapshot[0])
            _np.random.set_state(_rng_snapshot[1])
            _random.setstate(_rng_snapshot[2])
        logger.info(f"Champion contest: {dict(contest_results[CHAMPION_RIVAL['name']])}")

    for rival_name, wr in contest_2_win_rate(contest_results).items():
        if rival_name not in win_rate:
            win_rate[rival_name] = []
        win_rate[rival_name].append(wr)

    # ------- SAVE RESULTS -----------
    # --- Save the model only at the configured checkpoint cadence
    if (CHECKPOINT_FREQ > 0 and (e + 1) % CHECKPOINT_FREQ == 0) or (e + 1) == EPOCHS:
        _fname = CKPT_NAME_GEN(e + 1)
        policy_net.export_model(_fname, checkpoint_folder=CHECKPOINT_FOLDER)

    # ------ Store results
    epochs_results.append(dict(contest_results))

    # ---- Vc: live competence audit (Tests A + B), every K epochs ----
    if (
        live_audit_place_states
        and LIVE_AUDIT_EVERY_K_EPOCHS > 0
        and ((e + 1) % LIVE_AUDIT_EVERY_K_EPOCHS == 0 or (e + 1) == EPOCHS)
    ):
        _run_live_audit(epoch_1based=e + 1)

    if (FREQ_EPOCH_SAVING > 0 and (e + 1) % FREQ_EPOCH_SAVING == 0) or (
        e + 1
    ) == EPOCHS:
        logger.info("Saving results to disk...")
        pkl_path = path.join(CHECKPOINT_FOLDER, f"{EXPERIMENT_NAME}.pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(
                {
                    "epochs_results": epochs_results,
                    "loss_values": loss_data,
                    "grad_norm_data": grad_norm_data,
                    "win_rate": win_rate,
                    "q_values_history": q_values_history,
                },
                f,
            )

        # JSONL summary: append one checkpoint record per save, plus a final
        # record on the last save of the run. Lives under
        # ./results/<series>/ — CHECKPOINTS/ stays binary-only.
        jsonl_path = path.join(
            RESULTS_FOLDER, f"{EXPERIMENT_NAME}{SUMMARY_SUFFIX}"
        )
        # D1 only runs on the unified_autoreg schema (sample_states uses
        # Quarto_unified_bot); silently a no-op otherwise.
        d1_cfg = {
            "enabled": COMPUTE_D1_INLINE and TRANSITION_SCHEMA == "unified_autoreg",
            "n_states": D1_N_STATES,
            "n_last_states": N_LAST_STATES_FINAL,
            "oracle_depth": D1_ORACLE_DEPTH,
            "seed": D1_SEED,
        }
        ckpt_rec = build_checkpoint_record(
            epoch=e + 1,
            loss_data=loss_data,
            grad_norm_data=grad_norm_data,
            win_rate=win_rate,
            q_values_history=q_values_history,
            policy_net=policy_net,
            d1_config=d1_cfg,
        )
        append_record(jsonl_path, ckpt_rec)

        if (e + 1) == EPOCHS:
            config_snapshot = {
                "EXPERIMENT_NAME": EXPERIMENT_NAME,
                "STARTING_NET": STARTING_NET,
                "ARCHITECTURE": policy_net.name,
                "TRANSITION_SCHEMA": TRANSITION_SCHEMA,
                "DECOUPLED_TARGET_STYLE": DECOUPLED_TARGET_STYLE,
                "USE_MINIMAX_SELECT_TARGET": USE_MINIMAX_SELECT_TARGET,
                "MINIMAX_SELECT_DEPTH": MINIMAX_SELECT_DEPTH,
                "MINIMAX_DISABLE_AFTER_EPOCH": MINIMAX_DISABLE_AFTER_EPOCH,
                "LOSS_APPROACH": LOSS_APPROACH,
                "REWARD_FUNCTION": REWARD_FUNCTION,
                "LOSS_ALPHA_PLACE": LOSS_ALPHA_PLACE,
                "LOSS_ALPHA_SELECT": LOSS_ALPHA_SELECT,
                "LAMBDA_PLACE_WIN": LAMBDA_PLACE_WIN,
                "LAMBDA_SEL_MARGIN": LAMBDA_SEL_MARGIN,
                "LAMBDA_HOT": LAMBDA_HOT,
                "LAMBDA_ILLEGAL": LAMBDA_ILLEGAL,
                "LAMBDA_TRAP": LAMBDA_TRAP,
                "SEED": SEED,
                "WIN_MARGIN": WIN_MARGIN,
                "BATCH_SIZE": BATCH_SIZE,
                "EPOCHS": EPOCHS,
                "LR": LR,
                "LR_F": LR_F,
                "TAU": TAU,
                "GAMMA": GAMMA,
                "MAX_GRAD_NORM": MAX_GRAD_NORM,
                "MATCHES_PER_EPOCH": MATCHES_PER_EPOCH,
                "NUM_EPOCHs_BUFFER": NUM_EPOCHs_BUFFER,
                "N_LAST_STATES_INIT": N_LAST_STATES_INIT,
                "N_LAST_STATES_FINAL": N_LAST_STATES_FINAL,
                "N_LAST_STATES_ENDGAME": N_LAST_STATES_ENDGAME,
                "ENDGAME_FRACTION": ENDGAME_FRACTION,
                "TEMPERATURE_EXPLORE": TEMPERATURE_EXPLORE,
                "TEMPERATURE_EXPLOIT": TEMPERATURE_EXPLOIT,
                "TARGET_UPDATE_FREQ": TARGET_UPDATE_FREQ,
                "GEN_EXPERIENCE_BY_EPOCH": GEN_EXPERIENCE_BY_EPOCH,
                "mode_2x2": mode_2x2,
            }
            final_rec = build_final_record(
                exp_name=EXPERIMENT_NAME,
                epochs=EPOCHS,
                config=config_snapshot,
                loss_data=loss_data,
                grad_norm_data=grad_norm_data,
                win_rate=win_rate,
                q_values_history=q_values_history,
                policy_net=policy_net,
                d1_config=d1_cfg,
            )
            append_record(jsonl_path, final_rec)

    # ------- PLOT RESULTS -----------
    if (e + 1) % FREQ_EPOCH_PLOT_SHOW == 0 or (e + 1) == EPOCHS:
        logger.debug("Plotting results...")
        plot_boards_comp(
            *boards,
            q_place=q_place,
            q_select=q_select,
            experiment_name=EXPERIMENT_NAME,
            FREQ_EPOCH_SAVING=FREQ_EPOCH_SAVING,
            FOLDER_SAVE=CHECKPOINT_FOLDER,
            current_epoch=e + 1,
        )

        plot_Qv_progress(
            q_values_history,
            exp["outcome"],
            fig_num=4,
            DISPLAY_PLOT=True,
            done_v=exp["done"],
            PLOT_TYPE=Q_PLOT_TYPE,
            group_label="Outcome",
            experiment_name=EXPERIMENT_NAME,
            FREQ_EPOCH_SAVING=FREQ_EPOCH_SAVING,
            FOLDER_SAVE=CHECKPOINT_FOLDER,
            current_epoch=e + 1,
        )

        plot_Qv_horizon(
            q_place,
            q_select,
            exp["outcome"],
            exp["steps_to_terminal"],
            phase=exp.get("phase", None),
            fig_num=5,
            DISPLAY_PLOT=True,
            experiment_name=EXPERIMENT_NAME,
            FREQ_EPOCH_SAVING=FREQ_EPOCH_SAVING,
            FOLDER_SAVE=CHECKPOINT_FOLDER,
            current_epoch=e + 1,
        )

        plot_win_rate(
            *win_rate.items(),
            FREQ_EPOCH_SAVING=FREQ_EPOCH_SAVING,
            FOLDER_SAVE=CHECKPOINT_FOLDER,
            SMOOTHING_WINDOW=SMOOTHING_WINDOW,
            DISPLAY_PLOT=True,
            experiment_name=EXPERIMENT_NAME,
        )

        plot_loss(
            loss_data,
            FREQ_EPOCH_SAVING=FREQ_EPOCH_SAVING,
            FOLDER_SAVE=CHECKPOINT_FOLDER,
            DISPLAY_PLOT=True,
            experiment_name=EXPERIMENT_NAME,
        )

        plot_grad_norm(
            grad_norm_data,
            MAX_GRAD_NORM=MAX_GRAD_NORM,
            FREQ_EPOCH_SAVING=FREQ_EPOCH_SAVING,
            FOLDER_SAVE=CHECKPOINT_FOLDER,
            DISPLAY_PLOT=True,
            experiment_name=EXPERIMENT_NAME,
        )
        logger.debug("Plots updated.")


logger.info("Training completed.")

plt.show(block=True)
