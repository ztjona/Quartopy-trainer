# -*- coding: utf-8 -*-

"""Compare training runs: plots loss and win rate by epoch.

Usage:
  compare_training.py <experiment_name> [--param=<param>]
  compare_training.py -h | --help

Arguments:
  <experiment_name>  Experiment family name (e.g. MA_tempRegresive). Supports
                     a single name; for multi-experiment combos edit BASELINEs
                     directly.

Options:
  --param=<param>    Parameter name used in the sweep folder names
                     [default: N_LAST_STATES_INIT].
"""

import json
import os
import pickle
import subprocess
import sys
from datetime import datetime
import numpy as np
from docopt import docopt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.colors as pc
from pathlib import Path
import re
import colorsys
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from QuartoRL.results_io import compute_wr_trend  # noqa: E402

# Configuration
# EXPERIMENT_NAME can be a single string or a list of experiment names to combine
# Examples:
#   EXPERIMENT_NAME = "B02replicate"  # Single experiment
#   EXPERIMENT_NAME = ["B02replicate", "B03_verLR"]  # Multiple experiments
# EXPERIMENT_NAME = "B02replicate"  # or ["B02replicate", "B03_verLR"] for combined
# EXPERIMENT_NAME = ["B02replicate", "B03_verLR"]  # for combined
# EXPERIMENT_NAME = "C01b_validate_N8" # previous results invalid!
# EXPERIMENT_NAME = "Aa_replay"
# PARAM_NAME = "NUM_EPOCHs_BUFFER"  # Parameter being varied
# EXPERIMENT_NAME = "Ab_data"
# PARAM_NAME = "N_LAST_STATES_INIT"
# EXPERIMENT_NAME = "Ac_fine"
# EXPERIMENT_NAME = "Ad_states_endgame"
# PARAM_NAME = "N_LAST_STATES_INIT"
# Before fixing replay buffer bug, results are invalid:
# EXPERIMENT_NAME = "GA_Bellman"
# PARAM_NAME = "N_LAST_STATES_INIT"
# EXPERIMENT_NAME = "HA_mask"
# PARAM_NAME = "N_LAST_STATES_INIT"
# EXPERIMENT_NAME = "IA_unbound"
# PARAM_NAME = "N_LAST_STATES_INIT"
# EXPERIMENT_NAME = "JA_final"
# PARAM_NAME = "N_LAST_STATES_INIT"
# EXPERIMENT_NAME = "KA_coupled"
# PARAM_NAME = "N_LAST_STATES_INIT"


EXPERIMENT_NAME = "LB_mcSelect"
PARAM_NAME = "N_LAST_STATES_INIT"

# BASELINEs: Include specific runs from previous experiments as reference points
# Format: List of dicts mapping experiment name to list of parameter values
# Examples:
#   [{"B02replicate": [1e-3, 5e-4]}, {"B03_verLR": [7e-4, 2e-3]}]
#   - Includes runs with LR=1e-3 and LR=5e-4 from B02replicate
#   - Includes runs with LR=7e-4 and LR=2e-3 from B03_verLR
#   [{"B02replicate": [1e-3]}]  # Include only one specific run

BASELINEs = [
    # {"B02replicate": [5e-4]}, # 10k epochs instead of 5k
    # {"B02replicate": [1e-3, 5e-4]},
    # {"B03_verLR": [7e-4, 2e-3]},
    # {"B03_verLR": [2e-3]},
    # {"Aa_replay": [8, 1024]},
    # {"Ab_data": [8]},
    # {"Ab_data": [4, 8, 12]},
    {"Aa_replay": [8]},
    {"JA_final": [3]},
    {"LA_mcSelect": [2]},
    # {"LA_mcSelect": [2, 3]},
    {"MA_tempRegresive": [2, 4]},
    {"ME_endgame": [0.5]},
    {"Ta_minimaxSelect": [2]},  # [2] matches DEPTH_2 → Ta(1)0514, the depth=2 champion candidate
    {"Wa_oracleStates": [8]},
    {"Yb_hotChamp": ["(2)", "(3)"]},  # both champion seeds: s5 / s7 controls
]
# BASELINEs = []  # Disable baselines

CHECKPOINT_BASE = "./CHECKPOINTS/"

# Rivals shown in the win-rate plot and summary table. bot_loss-BT saturates
# near 95% and hides regressions (Zb_trap: -0.5 pp vs BT, +43% punisher losses),
# so the champion replaces it. Runs trained before trainRL.py recorded champYb
# per epoch read it from tools/eval_vs_champion.py's sidecar instead.
PLOT_RIVALS = ["champYb", "bot_random"]
CHAMPION_RIVAL = "champYb"


# Plot toggles - set to False to disable specific plots
PLOT_CONFIG = {
    "loss": True,
    "win_rate": True,
    "grad_norm": True,
}


def to_numpy(value):
    """Convert various types to numpy arrays, handling PyTorch tensors."""
    if hasattr(value, "detach"):  # PyTorch tensor
        return value.detach().cpu().numpy()
    elif hasattr(value, "__iter__") and not isinstance(value, (str, dict)):
        return np.array(value)
    else:
        return value


def _find_chromium():
    """Find a Chromium-based browser (Edge or Chrome) on Windows."""
    for prog_var in ("PROGRAMFILES", "PROGRAMFILES(X86)"):
        base = os.environ.get(prog_var, "")
        if not base:
            continue
        for rel in (
            os.path.join("Google", "Chrome", "Application", "chrome.exe"),
            os.path.join("Microsoft", "Edge", "Application", "msedge.exe"),
        ):
            p = os.path.join(base, rel)
            if os.path.isfile(p):
                return p
    return None


def save_figure_png(fig, png_path, width=1200, height=600):
    """Save plotly figure as PNG, using kaleido if available, else headless browser."""
    # Try kaleido first (works headlessly without a browser)
    try:
        fig.write_image(str(png_path), width=width, height=height, scale=2)
        return
    except Exception as e:
        print(f"⚠ kaleido export failed ({e}). Trying browser fallback.")

    browser = _find_chromium()
    if not browser:
        html_path = Path(png_path).with_suffix(".html")
        fig.write_html(str(html_path), include_plotlyjs="cdn")
        print(f"\u26a0 No browser found. Saved HTML instead: {html_path}")
        return

    tmp_html = Path(png_path).with_suffix(".tmp.html")
    try:
        fig.write_html(str(tmp_html), include_plotlyjs=True, auto_open=False)
        abs_png = str(Path(png_path).resolve())
        abs_html = str(tmp_html.resolve())
        subprocess.run(
            [
                browser,
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                "--no-first-run",
                f"--screenshot={abs_png}",
                f"--window-size={width},{height}",
                "--force-device-scale-factor=2",
                "--virtual-time-budget=10000",
                abs_html,
            ],
            timeout=30,
            capture_output=True,
        )
        if not Path(png_path).exists():
            raise RuntimeError("Screenshot not created")
    except Exception as e:
        print(f"\u26a0 PNG export failed ({e}). Saving HTML instead.")
        html_path = Path(png_path).with_suffix(".html")
        fig.write_html(str(html_path), include_plotlyjs="cdn")
    finally:
        if tmp_html.exists():
            tmp_html.unlink()


def generate_rainbow_colors(n):
    """Generate n evenly-spaced rainbow colors from blue to red."""
    colors = []
    for i in range(n):
        hue = 0.667 - (i / max(n - 1, 1)) * 0.667  # blue to red
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.90)
        colors.append(
            "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))
        )
    return colors


def assign_colors(folders):
    """Assign colors: rainbow (blue→red) for experiments, Dark2 palette for baselines."""
    exp_indices = [i for i, f in enumerate(folders) if not f.get("is_baseline", False)]
    base_indices = [i for i, f in enumerate(folders) if f.get("is_baseline", False)]

    exp_colors = generate_rainbow_colors(len(exp_indices))
    base_palette = pc.qualitative.Dark2

    color_map = {}
    for j, idx in enumerate(exp_indices):
        color_map[idx] = exp_colors[j]
    for j, idx in enumerate(base_indices):
        color_map[idx] = base_palette[j % len(base_palette)]

    return [color_map[i] for i in range(len(folders))]


def format_param_value(value):
    """Format parameter value intelligently.

    - Values >= 1: show as integers or decimals (4, 8, 12, 16)
    - Values < 0.001: scientific notation (5e-04, 1e-03)
    - Values 0.001-1: decimal notation (0.001, 0.5)
    - Strings: return as is
    """
    if isinstance(value, str):
        return value
    
    if value >= 1:
        # Show as integer if it's a whole number, otherwise 1 decimal
        if value == int(value):
            return f"{int(value)}"
        else:
            return f"{value:.1f}"
    elif value < 0.001:
        # Use scientific notation for very small values
        return f"{value:.0e}"
    else:
        # Use decimal notation for values between 0.001 and 1
        return f"{value:.4g}"


def extract_param_value(folder_name):
    """Extract parameter value from folder name based on PARAM_NAME."""
    # Pattern: Experiment(X)MMDD_PARAM_NAME_VALUE
    # Examples: "LR_1e-5", "N_LAST_STATES_INIT_8", "BATCH_SIZE_32", "ARCH_S1_deepConv"
    pattern = rf"{PARAM_NAME}_(.+)$"
    match = re.search(pattern, folder_name)
    if match:
        val_str = match.group(1)
        try:
            return float(val_str)
        except ValueError:
            return val_str

    # Fallback to LR_ pattern for old experiments
    match = re.search(r"LR_([0-9.e-]+)", folder_name)
    if match:
        return float(match.group(1))
    return None


def extract_param_name_from_folder(folder_name):
    """Extract the actual parameter name from a folder name.

    Pattern: ExpName(idx)MMDD_PARAM_NAME_VALUE
    Examples:
      B02replicate(6)0121_LR_0.0005 -> LR
      Aa_replay(2)0226_NUM_EPOCHs_BUFFER_8 -> NUM_EPOCHs_BUFFER
      Ab_data(4)0302_N_LAST_STATES_INIT_8 -> N_LAST_STATES_INIT
    """
    # Strip the trailing numeric value, then extract param name after the date
    match = re.match(r".*?\)\d{4}_(.+)_[0-9.e-]+$", folder_name, re.IGNORECASE)
    if match:
        return match.group(1)
        
    # Generic fallback: just extract everything after date, split by first _
    match = re.match(r".*?\)\d{4}_(.+)$", folder_name, re.IGNORECASE)
    if match:
        tag = match.group(1)
        if "_" in tag:
            return tag.split("_", 1)[0]
        return "Sweep"
    return None

def extract_auto_param(folder_name):
    # Returns (name, value)
    match = re.match(r".*?\)\d{4}_(.+)$", folder_name)
    if not match:
        return None, None
    tag = match.group(1)
    
    m = re.match(r"^([A-Za-z_]+?)_((?:[0-9]|S[0-9]).*)$", tag)
    if m:
        name = m.group(1)
        val_str = m.group(2)
        try:
            return name, float(val_str)
        except ValueError:
            return name, val_str

    # Generic split on last underscore if the above fails
    m = re.match(r"^(.+)_([0-9.e-]+)$", tag)
    if m:
        name = m.group(1)
        val_str = m.group(2)
        try:
            return name, float(val_str)
        except ValueError:
            return name, val_str
            
    return "Sweep", tag

def extract_trailing_numeric_value(folder_name):
    """Extract the trailing numeric token from a folder name.

    Examples:
      Aa_replay(2)0226_NUM_EPOCHs_BUFFER_8 -> 8
      B02replicate(6)0121_LR_0.0005 -> 0.0005
    """
    match = re.search(
        r"_([0-9]+(?:\.[0-9]+)?(?:e-?[0-9]+)?)$", folder_name, re.IGNORECASE
    )
    if match:
        return float(match.group(1))
    return None


def extract_run_index(folder_name):
    """Extract the run index N from the (N) part of a folder name.

    Examples:
      Pa_frozenTrunkSelect(1)0511 -> 1
      QC_unifiedNoMask(3)0512    -> 3
    """
    match = re.search(r"\((\d+)\)", folder_name)
    if match:
        return float(match.group(1))
    return None


def numeric_value_matches(value, candidates, atol=1e-12, rtol=1e-9):
    """Return True if value matches any candidate using numeric tolerance."""
    if not isinstance(value, (int, float)):
        return False
    for candidate in candidates:
        if np.isclose(value, float(candidate), atol=atol, rtol=rtol):
            return True
    return False


def find_experiment_folders(base_path, experiment_names):
    """Find all checkpoint folders matching the experiment pattern(s).

    Args:
        base_path: Base path to checkpoints
        experiment_names: Single experiment name string or list of experiment names

    Returns:
        List of folder dictionaries sorted by parameter value
    """
    checkpoint_path = Path(base_path)

    # Ensure experiment_names is a list
    if isinstance(experiment_names, str):
        experiment_names = [experiment_names]

    folders = []

    # Search for each experiment pattern (case-insensitive on Linux)
    for exp_name in experiment_names:
        exp_name_lower = exp_name.lower()
        for folder in checkpoint_path.iterdir():
            if not folder.is_dir():
                continue
            if not folder.name.lower().startswith(exp_name_lower):
                continue
            param_value = extract_param_value(folder.name)
            param_name = PARAM_NAME
            
            if param_value is None:
                auto_name, auto_value = extract_auto_param(folder.name)
                if auto_value is not None:
                    param_name = auto_name
                    param_value = auto_value
            
            if param_value is None:
                param_value = extract_run_index(folder.name)
                param_name = "run"
            
            if param_value is not None:
                folders.append(
                    {
                        "path": folder,
                        "name": folder.name,
                        "param_value": param_value,
                        "param_name": param_name,
                        "experiment": exp_name,
                        # Matching is case-insensitive, so the on-disk prefix is
                        # the authoritative spelling of the series name. Keep it
                        # so the results folder can't fork on casing.
                        "experiment_canonical": folder.name[: len(exp_name)],
                        "is_baseline": False,
                    }
                )

    # Sort by parameter value (handle mixed str/float gracefully)
    folders.sort(key=lambda x: (0, x["param_value"]) if isinstance(x["param_value"], (int, float)) else (1, str(x["param_value"])))
    return folders


def load_baseline_experiments(base_path, baselines):
    """Load specific baseline experiments from previous runs.

    Args:
        base_path: Base path to checkpoints
        baselines: List of dicts like [{"B02replicate": [1e-3, 5e-4]}, {"B03_verLR": [7e-4]}]
                   Each dict maps experiment name to list of parameter values to include

    Returns:
        List of folder dictionaries for baseline experiments
    """
    if not baselines:
        return []

    checkpoint_path = Path(base_path)
    baseline_folders = []

    for baseline_dict in baselines:
        for exp_name, param_values in baseline_dict.items():
            # Find all folders for this experiment
            pattern = f"{exp_name}*"
            for folder in checkpoint_path.glob(pattern):
                if folder.is_dir():
                    # Baselines should adapt to any parameter name.
                    # 1) Try current PARAM_NAME-based extractor (for backwards compatibility)
                    # 2) Fallback to trailing numeric token in folder name
                    param_value = extract_param_value(folder.name)
                    param_name = PARAM_NAME

                    if param_value is None:
                        auto_name, auto_value = extract_auto_param(folder.name)
                        if auto_value is not None:
                            param_name = auto_name
                            param_value = auto_value

                    # Only include if parameter value matches one of the specified values.
                    # If the extracted value is non-numeric (e.g. "HOT_1.0_seedB"), fall
                    # back to matching by run index (N) in the folder name so that e.g.
                    # {"Yb_hotChamp": [3]} picks up Yb_hotChamp(3)…
                    # String entries are run tags matched against the folder
                    # name, e.g. "(2)" — unambiguous where a value is not
                    # ({"Yb_hotChamp": [2]} matches HOT_2.0 = Yb(4)).
                    tags = [v for v in param_values if isinstance(v, str)]
                    values = [v for v in param_values if not isinstance(v, str)]
                    tag = next((t for t in tags if t in folder.name), None)
                    if tag is not None:
                        baseline_folders.append(
                            {
                                "path": folder,
                                "name": folder.name,
                                "param_value": float(tag.strip("()")) if tag.strip("()").isdigit() else tag,
                                "param_name": "run_i",
                                "experiment": exp_name,
                                "is_baseline": True,
                            }
                        )
                        continue
                    matched = param_value is not None and numeric_value_matches(
                        param_value, values
                    )
                    if not matched and not isinstance(param_value, (int, float)):
                        run_idx_m = re.search(r"\((\d+)\)", folder.name)
                        if run_idx_m:
                            run_idx = float(run_idx_m.group(1))
                            if numeric_value_matches(run_idx, values):
                                matched = True
                                param_value = run_idx
                                param_name = "run_i"
                    if matched:
                        baseline_folders.append(
                            {
                                "path": folder,
                                "name": folder.name,
                                "param_value": param_value,
                                "param_name": param_name,
                                "experiment": exp_name,
                                "is_baseline": True,
                            }
                        )

    # Sort by parameter value
    baseline_folders.sort(key=lambda x: x["param_value"])
    return baseline_folders


def load_experiment_data(folder_info):
    """Load the pickle file from an experiment folder."""
    pkl_pattern = f"{folder_info['name']}.pkl"
    pkl_path = folder_info["path"] / pkl_pattern

    # If exact match not found, try to find any pkl file
    if not pkl_path.exists():
        pkl_files = list(folder_info["path"].glob("*.pkl"))
        if pkl_files:
            pkl_path = pkl_files[0]
        else:
            return None

    try:
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        return data
    except Exception:
        pass

    # Fallback: file was pickle.dump'd with CUDA tensors.
    # torch.load's map_location only works for torch.save'd files.
    # We need a custom Unpickler to remap CUDA storages to CPU.
    try:
        import io
        import torch

        class _CpuUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "torch.storage" and name == "_load_from_bytes":
                    return lambda b: torch.load(
                        io.BytesIO(b), map_location="cpu", weights_only=False
                    )
                return super().find_class(module, name)

        with open(pkl_path, "rb") as f:
            data = _CpuUnpickler(f).load()
        return data
    except Exception as e:
        print(f"Error loading {pkl_path}: {e}")
        return None


def load_champion_sidecar(folder_info):
    """Post-hoc WR vs the champion, per saved checkpoint, or None.

    Written by tools/eval_vs_champion.py to
    results/<series>/<exp>.vs_<champion>.jsonl.
    """
    name = folder_info["name"]
    path = Path("results") / name.split("(")[0] / f"{name}.vs_{CHAMPION_RIVAL}.jsonl"
    if not path.exists():
        return None
    recs = sorted(
        (json.loads(line) for line in path.open() if line.strip()),
        key=lambda r: r["epoch"],
    )
    recs = [r for r in recs if r["epoch"] > 0]
    if not recs:
        return None
    return (
        np.array([r["epoch"] for r in recs]),
        np.array([r["win_rate"] for r in recs]),
    )


def _compute_run_metrics(data, tail_fraction=0.1, peak_window=100, sparse_window=3):
    """Return final-epoch metrics for one run.

    Tail averaging smooths the last-epoch noise; peak is taken over a moving
    average of the win rate so a single spiky epoch doesn't dominate.
    """
    loss_vals = to_numpy(data["loss_values"]["loss_values"])
    epoch_vals = data["loss_values"].get("epoch_values", [])
    n_epochs = len(epoch_vals) if hasattr(epoch_vals, "__len__") else 0

    if len(loss_vals) > 0:
        tail = max(1, int(len(loss_vals) * tail_fraction))
        final_loss = float(np.mean(loss_vals[-tail:]))  # type: ignore
    else:
        final_loss = float("nan")

    final_wrs, peak_wrs, trend_wrs = {}, {}, {}
    for rival, wr_list in data.get("win_rate", {}).items():
        wr = to_numpy(wr_list)
        if len(wr) == 0:
            final_wrs[rival] = peak_wrs[rival] = None
            trend_wrs[rival] = None
            continue
        tail_e = max(1, int(len(wr) * tail_fraction))
        final_wrs[rival] = float(np.mean(wr[-tail_e:]))  # type: ignore
        win = min(peak_window, len(wr))
        if win > 1 and len(wr) >= win:
            smoothed = np.convolve(wr, np.ones(win) / win, mode="valid")  # type: ignore
            peak_wrs[rival] = float(smoothed.max())
        else:
            peak_wrs[rival] = float(np.max(wr))  # type: ignore
        # Same trend statistic used in the JSONL final record so the
        # markdown table matches the machine-readable summary.
        trend_wrs[rival] = compute_wr_trend(wr, smooth_window=peak_window, back_half=True)

    # Checkpoint-level series (one point per saved checkpoint, many games each):
    # same tail fraction, peak over a short rolling mean, no trend statistic.
    for rival, (_, wr) in data.get("win_rate_sparse", {}).items():
        if rival in final_wrs:
            continue
        tail_e = max(1, int(len(wr) * tail_fraction))
        final_wrs[rival] = float(np.mean(wr[-tail_e:]))
        win = min(sparse_window, len(wr))
        peak_wrs[rival] = float(np.convolve(wr, np.ones(win) / win, mode="valid").max())
        trend_wrs[rival] = None

    return {
        "n_epochs": n_epochs,
        "final_loss": final_loss,
        "final_wrs": final_wrs,
        "peak_wrs": peak_wrs,
        "trend_wrs": trend_wrs,
    }


def _rivals_present(all_data):
    """PLOT_RIVALS that at least one run has data for, in PLOT_RIVALS order."""
    present = set()
    for data in all_data:
        if data is not None:
            present |= set(data.get("win_rate", {})) | set(data.get("win_rate_sparse", {}))
    return [r for r in PLOT_RIVALS if r in present]


def write_summary_md(all_data, folders, results_dir, exp_filename, exp_display):
    """Write a markdown summary table of per-run final metrics."""
    rival_names = _rivals_present(all_data)

    records = []
    for folder_info, data in zip(folders, all_data):
        if data is None:
            continue
        m = _compute_run_metrics(data)
        records.append(
            {
                "name": folder_info["name"],
                "param_value": folder_info["param_value"],
                "param_name": folder_info.get("param_name", PARAM_NAME),
                "is_baseline": folder_info.get("is_baseline", False),
                "experiment": folder_info.get("experiment", ""),
                **m,
            }
        )

    def fmt_wr(v):
        return f"{v:.1%}" if v is not None else "—"

    def fmt_loss(v):
        return f"{v:.4f}" if not np.isnan(v) else "—"

    def fmt_trend(t):
        """Slope in pp/1k epochs, with ↑ marker if 95% CI excludes zero on the
        positive side. '—' for missing / too-short series."""
        if not isinstance(t, dict):
            return "—"
        s = t.get("slope_pp_per_1000ep")
        if s is None:
            return "—"
        marker = "↑" if t.get("still_rising") else ""
        return f"{s:+.1f}{marker}"

    header = ["Run", "Param", "Epochs", "Final loss"]
    for r in rival_names:
        header.extend([f"Final vs {r}", f"Peak vs {r}", f"Trend vs {r}"])

    def render_table(recs):
        if not recs:
            return ""
        rows = []
        for rec in recs:
            row = [
                rec["name"],
                f"{rec['param_name']}={format_param_value(rec['param_value'])}",
                str(rec["n_epochs"]),
                fmt_loss(rec["final_loss"]),
            ]
            for r in rival_names:
                row.append(fmt_wr(rec["final_wrs"].get(r)))
                row.append(fmt_wr(rec["peak_wrs"].get(r)))
                row.append(fmt_trend(rec.get("trend_wrs", {}).get(r)))
            rows.append(row)
        widths = [
            max(len(str(h)), *(len(str(r[i])) for r in rows))
            for i, h in enumerate(header)
        ]
        out = [
            "| "
            + " | ".join(header[i].ljust(widths[i]) for i in range(len(header)))
            + " |",
            "|" + "|".join("-" * (w + 2) for w in widths) + "|",
        ]
        for r in rows:
            out.append(
                "| "
                + " | ".join(str(r[i]).ljust(widths[i]) for i in range(len(header)))
                + " |"
            )
        return "\n".join(out)

    exp_records = [r for r in records if not r["is_baseline"]]
    base_records = [r for r in records if r["is_baseline"]]

    # Derive which parameter(s) were actually varied from the experiment runs
    actual_param_names = list(dict.fromkeys(
        r.get("param_name", PARAM_NAME) for r in exp_records
    ))
    param_varied_str = ", ".join(f"`{p}`" for p in actual_param_names) if actual_param_names else f"`{PARAM_NAME}`"

    lines = [
        f"# Summary — {exp_display}",
        "",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
        f"Parameter varied: {param_varied_str}",
        f"Runs: {len(exp_records)} (+ {len(base_records)} baselines)",
        "",
        "Final metrics = mean over the last 10% of epochs. `Peak` = max of the "
        "smoothed win-rate curve reached at any point during training. "
        "`Trend` = OLS slope (pp per 1000 epochs) on the smoothed back half of "
        "the WR curve, decimated to the smoothing window for approximate "
        "independence; `↑` marks slopes whose 95% CI is strictly positive "
        "(i.e. the curve was still climbing at the end of training).",
        "",
    ]
    if any(d is not None and d.get("win_rate_sparse") for d in all_data):
        lines += [
            f"`{CHAMPION_RIVAL}` for runs trained before the per-epoch champion "
            "contest comes from `tools/eval_vs_champion.py` (one point per saved "
            "checkpoint, both sides T=0.1): final = mean of the last 10% of "
            "checkpoints, peak = max of a 3-checkpoint rolling mean, no trend.",
            "",
        ]

    if exp_records:
        lines += ["## Experiment runs", "", render_table(exp_records), ""]
    if base_records:
        lines += ["## Baselines", "", render_table(base_records), ""]

    if exp_records:
        lines += ["## Best runs (experiments only)", ""]
        valid_loss = [r for r in exp_records if not np.isnan(r["final_loss"])]
        if valid_loss:
            best_l = min(valid_loss, key=lambda r: r["final_loss"])
            lines.append(
                f"- Lowest final loss: **{best_l['name']}** — {fmt_loss(best_l['final_loss'])}"
            )
        for rival in rival_names:
            valid = [r for r in exp_records if r["final_wrs"].get(rival) is not None]
            if valid:
                best = max(valid, key=lambda r: r["final_wrs"][rival])
                lines.append(
                    f"- Highest final WR vs {rival}: **{best['name']}** — "
                    f"{fmt_wr(best['final_wrs'][rival])}"
                )
        lines.append("")

    summary_path = results_dir / f"summary_{exp_filename}.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path


def plot_losses(all_data, folders):
    """Create interactive Plotly plot for loss comparison."""
    fig = go.Figure()

    colors = assign_colors(folders)

    smoothing_window = 50  # Moving average window

    for idx, (folder_info, data) in enumerate(zip(folders, all_data)):
        if data is None:
            continue

        loss_values = to_numpy(data["loss_values"]["loss_values"])
        epoch_boundaries = to_numpy(data["loss_values"].get("epoch_values", []))
        param_value = folder_info["param_value"]
        is_baseline = folder_info.get("is_baseline", False)
        exp_name = folder_info.get("experiment", "")

        # Apply smoothing
        if len(loss_values) > smoothing_window:
            smoothed = np.convolve(
                loss_values, np.ones(smoothing_window) / smoothing_window, mode="valid"  # type: ignore
            )
        else:
            smoothed = loss_values

        # Convert iteration indices to epoch numbers using epoch_boundaries
        # epoch_boundaries[i] = last iteration index of epoch i
        if len(epoch_boundaries) > 0:
            iter_indices = np.arange(len(smoothed))
            # searchsorted: for each iteration, find which epoch it belongs to
            x_values = np.searchsorted(epoch_boundaries, iter_indices, side="left")  # type: ignore
        else:
            x_values = list(range(len(smoothed)))

        # Visual distinction for baselines: dashed line, reduced opacity
        line_style = "dot" if is_baseline else "solid"
        opacity = 0.6 if is_baseline else 0.8
        width = 2.0 if is_baseline else 2.5
        name_prefix = f"[{exp_name}] " if is_baseline else ""
        label_param = folder_info.get("param_name", PARAM_NAME)
        param_str = format_param_value(param_value)

        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=smoothed,
                mode="lines",
                name=f"{name_prefix}{label_param}={param_str}",
                line=dict(color=colors[idx], width=width, dash=line_style),
                opacity=opacity,
                hovertemplate=f"<b>{name_prefix}{label_param}={param_str}</b><br>Epoch: %{{x}}<br>Loss: %{{y:.4f}}<extra></extra>",
            )
        )

    fig.update_layout(
        title=f"Training Loss Comparison - {EXPERIMENT_NAME}",
        xaxis_title="Epoch",
        yaxis_title="Loss (Smoothed)",
        hovermode="x unified",
        template="plotly_white",
        autosize=True,
        legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
        margin=dict(l=60, r=20, t=50, b=50),
    )

    return fig


def plot_grad_norms(all_data, folders, clip_value=1.0):
    """Create interactive Plotly plot for pre-clip gradient norm comparison."""
    fig = go.Figure()

    colors = assign_colors(folders)
    smoothing_window = 50

    for idx, (folder_info, data) in enumerate(zip(folders, all_data)):
        if data is None:
            continue

        gn_data = data.get("grad_norm_data")
        if not gn_data:
            continue

        grad_norm_values = to_numpy(gn_data["grad_norm_values"])
        epoch_boundaries = to_numpy(gn_data.get("epoch_values", []))
        param_value = folder_info["param_value"]
        is_baseline = folder_info.get("is_baseline", False)
        exp_name = folder_info.get("experiment", "")

        if len(grad_norm_values) > smoothing_window:
            smoothed = np.convolve(
                grad_norm_values,
                np.ones(smoothing_window) / smoothing_window,
                mode="valid",
            )
        else:
            smoothed = grad_norm_values

        if len(epoch_boundaries) > 0:
            iter_indices = np.arange(len(smoothed))
            x_values = np.searchsorted(epoch_boundaries, iter_indices, side="left")
        else:
            x_values = list(range(len(smoothed)))

        line_style = "dot" if is_baseline else "solid"
        opacity = 0.6 if is_baseline else 0.8
        width = 2.0 if is_baseline else 2.5
        name_prefix = f"[{exp_name}] " if is_baseline else ""
        label_param = folder_info.get("param_name", PARAM_NAME)
        param_str = format_param_value(param_value)

        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=smoothed,
                mode="lines",
                name=f"{name_prefix}{label_param}={param_str}",
                line=dict(color=colors[idx], width=width, dash=line_style),
                opacity=opacity,
                hovertemplate=f"<b>{name_prefix}{label_param}={param_str}</b><br>Epoch: %{{x}}<br>Grad Norm: %{{y:.4f}}<extra></extra>",
            )
        )

    # Reference line at clip threshold
    if clip_value is not None:
        fig.add_hline(
            y=clip_value,
            line_dash="dash",
            line_color="red",
            opacity=0.5,
            annotation_text=f"clip={clip_value}",
            annotation_position="right",
        )

    fig.update_layout(
        title=f"Gradient Norm (pre-clip) Comparison - {EXPERIMENT_NAME}",
        xaxis_title="Epoch",
        yaxis_title="Grad Norm (Smoothed)",
        hovermode="x unified",
        template="plotly_white",
        autosize=True,
        legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
        margin=dict(l=60, r=20, t=50, b=50),
    )

    return fig


def plot_win_rates(all_data, folders):
    """Create interactive Plotly plots for win rate comparison against each rival.

    Plots one subplot per rival in PLOT_RIVALS that has data.
    """
    rival_names = _rivals_present(all_data)

    if not rival_names:
        print("No win rate data found!")
        return None

    # Create subplots for 2 rivals
    fig = make_subplots(
        rows=1,
        cols=len(rival_names),
        subplot_titles=[f"vs {rival}" for rival in rival_names],
        horizontal_spacing=0.12,
    )

    colors = assign_colors(folders)

    smoothing_window = 100  # Moving average window for win rates

    for idx, (folder_info, data) in enumerate(zip(folders, all_data)):
        if data is None:
            continue

        param_value = folder_info["param_value"]
        is_baseline = folder_info.get("is_baseline", False)
        exp_name = folder_info.get("experiment", "")
        win_rate_data = data.get("win_rate", {})
        sparse_data = data.get("win_rate_sparse", {})

        # Visual distinction for baselines
        line_style = "dot" if is_baseline else "solid"
        opacity = 0.6 if is_baseline else 0.8
        width = 2.0 if is_baseline else 2.5
        name_prefix = f"[{exp_name}] " if is_baseline else ""
        label_param = folder_info.get("param_name", PARAM_NAME)
        param_str = format_param_value(param_value)

        for rival_idx, rival_name in enumerate(rival_names):
            if rival_name in win_rate_data:
                win_rates = to_numpy(win_rate_data[rival_name])

                # Apply smoothing to win rates
                if len(win_rates) > smoothing_window:
                    smoothed_wr = np.convolve(
                        win_rates,  # type: ignore
                        np.ones(smoothing_window) / smoothing_window,
                        mode="valid",
                    )  # type: ignore
                    # x = last epoch inside the trailing window
                    epochs = list(range(smoothing_window, len(win_rates) + 1))
                else:
                    smoothed_wr = win_rates
                    epochs = list(range(1, len(win_rates) + 1))

                fig.add_trace(
                    go.Scatter(
                        x=epochs,
                        y=smoothed_wr,
                        mode="lines",
                        name=f"{name_prefix}{label_param}={param_str}",
                        line=dict(color=colors[idx], width=width, dash=line_style),
                        opacity=opacity,
                        hovertemplate=f"<b>{name_prefix}{label_param}={param_str}</b><br>Epoch: %{{x}}<br>Win Rate: %{{y:.2%}}<extra></extra>",
                        showlegend=(rival_idx == 0),  # Only show legend once
                    ),
                    row=1,
                    col=rival_idx + 1,
                )
            elif rival_name in sparse_data:
                ckpt_epochs, wr = sparse_data[rival_name]
                win = min(3, len(wr))
                smoothed_wr = np.convolve(wr, np.ones(win) / win, mode="valid")
                fig.add_trace(
                    go.Scatter(
                        x=ckpt_epochs[win - 1 :],
                        y=smoothed_wr,
                        mode="lines",
                        name=f"{name_prefix}{label_param}={param_str}",
                        line=dict(color=colors[idx], width=width, dash=line_style),
                        opacity=opacity,
                        hovertemplate=f"<b>{name_prefix}{label_param}={param_str}</b><br>Epoch: %{{x}}<br>Win Rate: %{{y:.2%}} (checkpoint eval)<extra></extra>",
                        showlegend=(rival_idx == 0),
                    ),
                    row=1,
                    col=rival_idx + 1,
                )

    # Add 50% reference line to each subplot
    for rival_idx in range(len(rival_names)):
        fig.add_hline(
            y=0.5,
            line_dash="dash",
            line_color="gray",
            opacity=0.5,
            row=1,  # type: ignore
            col=rival_idx + 1,  # type: ignore
        )

    fig.update_layout(
        title_text=f"Win Rate Comparison - {EXPERIMENT_NAME}",
        template="plotly_white",
        autosize=True,
        hovermode="x unified",
        margin=dict(l=60, r=20, t=50, b=50),
    )

    # Update y-axes
    for rival_idx in range(len(rival_names)):
        fig.update_yaxes(
            title_text="Win Rate",
            range=[0, 1],
            tickformat=".0%",
            row=1,
            col=rival_idx + 1,
        )
        fig.update_xaxes(title_text="Epoch", row=1, col=rival_idx + 1)

    return fig


def main():
    """Main execution function - generates loss and win rate plots."""
    args = docopt(__doc__)
    global EXPERIMENT_NAME, PARAM_NAME
    EXPERIMENT_NAME = args["<experiment_name>"]
    PARAM_NAME = args["--param"]

    exp_names = (
        EXPERIMENT_NAME if isinstance(EXPERIMENT_NAME, list) else [EXPERIMENT_NAME]
    )
    exp_display = " + ".join(exp_names)
    exp_filename = "_".join(exp_names)

    print(f"\n{'='*80}")
    print(f"TRAINING COMPARISON: {exp_display}")
    print(f"{'='*80}\n")

    folders = find_experiment_folders(CHECKPOINT_BASE, EXPERIMENT_NAME)

    if not folders:
        patterns = ", ".join([f"{name}*" for name in exp_names])
        print(f"No experiment folders found matching patterns: {patterns}")
        return

    # Folder matching is case-insensitive, so `ZA_legal` and `Za_legal` both find
    # the same checkpoints. Name the output from the on-disk spelling, not from
    # what was typed, or results/ forks into two differently-cased series dirs.
    canonical = {}
    for folder in folders:
        canonical.setdefault(folder["experiment"], folder["experiment_canonical"])
    typed_names = exp_names
    exp_names = [canonical.get(name, name) for name in typed_names]
    if exp_names != typed_names:
        print(f"Note: series name normalised to on-disk casing: {' + '.join(exp_names)}")
    exp_display = " + ".join(exp_names)
    exp_filename = "_".join(exp_names)

    print(f"Found {len(folders)} experiment variants:")
    for folder in folders:
        exp_tag = (
            f" [{folder.get('experiment', 'unknown')}]" if len(exp_names) > 1 else ""
        )
        label_p = folder.get("param_name", PARAM_NAME)
        print(
            f"  - {folder['name']}{exp_tag} ({label_p}={format_param_value(folder['param_value'])})"
        )

    baseline_folders = load_baseline_experiments(CHECKPOINT_BASE, BASELINEs)
    if baseline_folders:
        print(f"\nIncluding {len(baseline_folders)} baseline experiments:")
        for folder in baseline_folders:
            print(
                f"  - [BASELINE] {folder['name']} [{folder.get('experiment', 'unknown')}] ({PARAM_NAME}={format_param_value(folder['param_value'])})"
            )
        folders = folders + baseline_folders

    print(f"\nLoading data from {len(folders)} pickle files...")
    all_data = []

    with tqdm(total=len(folders), desc="Loading experiments", unit="file") as pbar:
        for folder in folders:
            data = load_experiment_data(folder)
            if data is not None and CHAMPION_RIVAL not in data.get("win_rate", {}):
                sidecar = load_champion_sidecar(folder)
                if sidecar is not None:
                    data["win_rate_sparse"] = {CHAMPION_RIVAL: sidecar}
            all_data.append(data)
            pbar.set_postfix_str(f"{'✓' if data else '✗'} {folder['name'][:30]}...")
            pbar.update(1)

    results_dir = Path("results") / exp_filename
    results_dir.mkdir(parents=True, exist_ok=True)

    print("\nGenerating loss, grad norm and win rate plots...")

    fig_loss = plot_losses(all_data, folders)
    fig_gn = plot_grad_norms(all_data, folders) if PLOT_CONFIG.get("grad_norm") else None
    fig_wr = plot_win_rates(all_data, folders) if PLOT_CONFIG.get("win_rate") else None

    # Save as PNG
    loss_path = results_dir / f"comparison_loss_{exp_filename}.png"
    save_figure_png(fig_loss, loss_path)
    print(f"✓ Loss plot saved ({loss_path})")

    if fig_gn is not None:
        gn_path = results_dir / f"comparison_grad_norm_{exp_filename}.png"
        save_figure_png(fig_gn, gn_path)
        print(f"✓ Grad norm plot saved ({gn_path})")

    if fig_wr is not None:
        wr_path = results_dir / f"comparison_win_rate_{exp_filename}.png"
        save_figure_png(fig_wr, wr_path, width=1400)
        print(f"✓ Win rate plot saved ({wr_path})")

    summary_path = write_summary_md(
        all_data, folders, results_dir, exp_filename, exp_display
    )
    print(f"✓ Summary saved ({summary_path})")

    print(f"\n✓ All plots saved to: {results_dir}/")
    print("\nOpening plots in browser...")
    fig_loss.show(renderer="browser")
    if fig_gn is not None:
        fig_gn.show(renderer="browser")
    if fig_wr is not None:
        fig_wr.show(renderer="browser")


if __name__ == "__main__":
    main()
