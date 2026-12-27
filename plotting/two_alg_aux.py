"""Plots the per-environment decrease in overestimation of one algorithm over another."""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plot_common  # Must precede pyplot, as it selects the backend
from plot_common import env_name_preprocessor, generate_alg_score_files
from plot_pfrl import pretty_utils


def get_data(score_files, key):
    """Returns the mean of the `key` column of each run."""
    jobwise_datapoints = []
    for score_file in score_files:
        scores = pd.read_csv(score_file, delimiter="\t")
        if key not in scores:
            print(
                f"Key {key} not found in {score_file}. Available keys: {list(scores.columns)}"
            )
            continue
        jobwise_datapoints.append(scores[key].mean())
    return jobwise_datapoints


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ablation-11",
        action="store_true",
        help="Whether or not to plot only the 11 overestimation environments.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        help="The directory where all the environments are stored, e.g., all_results/ALE",
        required=True,
    )
    args = parser.parse_args()

    results_dir = args.results_dir
    env_directories = sorted(
        pretty_utils.get_top_level_directories(results_dir)
    )  # Environment subfolders
    if args.ablation_11:
        env_directories = plot_common.select_ablation_11(env_directories)

    alg1 = "double_dqn_tuned/adam/sse"
    alg2 = "double_head_ddql_tuned/adam/sse"

    y_labels = {
        "overestimation": "Overestimation Decrease",
        "overestimation_pct": "% Decrease in Overestimation",
    }

    # Range of the change in overestimation (alg2 - alg1)
    clip_range = {
        "overestimation": (-8, 20),
    }

    # Mean overestimation of both algorithms, for environments where both have data
    results = {}
    for env in env_directories:
        alg_data = [
            get_data(
                generate_alg_score_files(results_dir, env, alg), key="overestimation"
            )
            for alg in [alg1, alg2]
        ]
        if all(alg_data):
            results[env] = [np.mean(data) for data in alg_data]

    os.makedirs("aux_figs", exist_ok=True)
    for plot_key, y_label in y_labels.items():
        fig, ax = plt.subplots(figsize=(2.5, 3) if args.ablation_11 else (12, 6))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        diffs = {}
        for env, (alg1_val, alg2_val) in results.items():
            diff = alg2_val - alg1_val
            if plot_key == "overestimation_pct":
                diff = diff / (abs(alg1_val) + 1e-8) * 100
            if plot_key in clip_range:
                diff = np.clip(diff, *clip_range[plot_key])
            diffs[env] = diff

        # Bars show the decrease in overestimation, from smallest to largest
        sorted_pairs = sorted(diffs.items(), key=lambda pair: pair[1])[::-1]
        for (env, diff), color in zip(
            sorted_pairs, plot_common.gradient_colors(len(sorted_pairs))
        ):
            ax.bar(env_name_preprocessor(env), -diff, color=color, alpha=0.6)

        plt.yticks(fontsize=14)
        plt.xticks(rotation=90, fontsize=12)
        ax.set_ylabel(y_label, fontsize=12 if args.ablation_11 else 17)
        ax.set_title("Overestimation", fontsize=16 if args.ablation_11 else 20)

        plt.tight_layout()
        if args.ablation_11:
            plt.subplots_adjust(left=0.25, right=0.99, top=0.93, bottom=0.3)
        else:
            plt.subplots_adjust(left=0.1, right=0.99, top=0.93, bottom=0.27)
        plt.savefig("aux_figs/" + plot_key + ".pdf")
        plt.close(fig)
