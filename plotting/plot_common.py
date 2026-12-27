"""Helpers shared by the plotting scripts."""

import os

import matplotlib

matplotlib.use("Agg")  # Needed to run without X-server
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from plot_pfrl import pretty_utils

plt.rcParams["font.family"] = "Georgia"
plt.rcParams["font.serif"] = ["Georgia"]

NUM_EVALS = 200  # Number of evaluations in a completed run
EVAL_INTERVAL = 250_000  # Steps between evaluations

ATARI_5 = [
    "BattleZone-v5",
    "DoubleDunk-v5",
    "NameThisGame-v5",
    "Phoenix-v5",
    "Qbert-v5",
]
OVERESTIMATION_6 = [
    "Alien-v5",
    "Asterix-v5",
    "Seaquest-v5",
    "SpaceInvaders-v5",
    "WizardOfWor-v5",
    "Zaxxon-v5",
]
ABLATION_11 = ATARI_5 + OVERESTIMATION_6


def env_name_preprocessor(env_name):
    """Strips the version suffix from an environment name."""
    if "NoFrameskip-v4" in env_name:
        return env_name.replace("NoFrameskip-v4", "")
    return env_name.replace("-v5", "")


def select_ablation_11(env_directories):
    """Restricts to the ablation-11 environments, all of which must be present."""
    missing = set(ABLATION_11) - set(env_directories)
    assert not missing, f"Missing results for {sorted(missing)}"
    return [env for env in env_directories if env in ABLATION_11]


def generate_alg_score_files(results_dir, env, alg):
    """Returns the non-empty scores.txt of every seed in results_dir/env/alg.

    Returns an empty list if the algorithm was not run on the environment.
    """
    seeds_dir = os.path.join(results_dir, env, alg)
    if not os.path.isdir(seeds_dir):
        return []
    score_files = []
    for seed_folder in pretty_utils.get_top_level_directories(seeds_dir):
        if not seed_folder.isdigit():
            print(
                f"Skipping {os.path.join(seeds_dir, seed_folder)}: not a seed directory"
            )
            continue
        # Raises an error if the seed has no scores.txt
        score_file = pretty_utils.find_file(
            "scores.txt", os.path.join(seeds_dir, seed_folder)
        )
        if len(pd.read_csv(score_file, delimiter="\t")) == 0:
            print(f"Skipping {score_file}: no evaluations")
            continue
        score_files.append(score_file)
    return score_files


def get_column(scores, key):
    if key == "overestimation":
        return scores["mean_q_value"] - scores["mean_return"]
    return scores[key]


def get_alg_score_data(score_files, key="mean"):
    """Loads the `key` curve of each completed run, skipping incomplete ones."""
    score_list = []
    for score_file in score_files:
        scores = pd.read_csv(score_file, delimiter="\t")
        if len(scores) != NUM_EVALS:
            print(
                f"Skipping {score_file}: has {len(scores)} evaluations, expected {NUM_EVALS}"
            )
        elif key not in scores:
            print(f"Skipping {score_file}: no column {key}")
        else:
            score_list.append(get_column(scores, key))
    steps = EVAL_INTERVAL * np.arange(1, NUM_EVALS + 1)
    return steps, score_list


def gradient_colors(num_colors):
    """Returns `num_colors` colors running from green to violet."""
    cmap = LinearSegmentedColormap.from_list(
        "gbiv_gradient", ["green", "blue", "indigo", "violet"], N=num_colors
    )
    return [cmap(i / max(num_colors - 1, 1)) for i in range(num_colors)]


def create_legend_figure(
    algorithms, alg_names, alg_colors, vertical_legend, fig_file="figs/legend.pdf"
):
    """Saves a figure containing only the legend."""
    legend_handles = [
        Patch(facecolor=alg_colors[alg], edgecolor="none", label=alg_names[alg])
        for alg in algorithms
    ]
    fig_legend = plt.figure()
    legend = fig_legend.legend(
        handles=legend_handles,
        loc="center",
        frameon=False,
        fontsize=19,
        ncols=1 if vertical_legend else max(1, len(algorithms) // 2),
    )

    # Adjust figure size to fit the legend
    fig_legend.canvas.draw()
    bbox = legend.get_window_extent().transformed(fig_legend.dpi_scale_trans.inverted())
    fig_legend.set_size_inches(bbox.width, bbox.height)

    fig_legend.savefig(fig_file, bbox_inches="tight", transparent=True)
    plt.close(fig_legend)
