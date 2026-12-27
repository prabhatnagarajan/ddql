"""Plots the per-environment change in performance of one algorithm over another."""

import argparse
import os

import ale_utils
import matplotlib.pyplot as plt
import numpy as np
import plot_common  # Must precede pyplot, as it selects the backend
from matplotlib.ticker import ScalarFormatter
from plot_common import (
    env_name_preprocessor,
    generate_alg_score_files,
    get_alg_score_data,
)
from plot_pfrl import plot_utils, pretty_utils

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--png", action="store_true", help="Whether to use a png file for plots"
    )
    parser.add_argument(
        "--hns",
        action="store_true",
        help="Whether or not to use hns instead of normal score",
    )
    parser.add_argument(
        "--auc",
        action="store_true",
        help="Whether or not to use the area under the curve.",
    )
    parser.add_argument(
        "--overestimation-11",
        action="store_true",
        help="Whether to plot only the Overestimation-11 environments",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        help="The directory where all the environments are stored, e.g., all_results/ALE",
        required=True,
    )
    parser.add_argument(
        "--no-versus",
        action="store_true",
        help="Whether or not to include versus in the title.",
    )
    args = parser.parse_args()

    results_dir = args.results_dir
    env_directories = sorted(
        pretty_utils.get_top_level_directories(results_dir)
    )  # Environment subfolders
    if args.overestimation_11:
        env_directories = plot_common.select_ablation_11(env_directories)

    alg1 = "double_dqn_tuned/adam/sse"
    alg2 = "double_head_ddql_tuned/adam/sse"

    alg_names = {
        "double_dqn_tuned/adam/sse": "Double DQN",
        "double_head_ddql_tuned/adam/sse": "DDQL",
        "mlp_ddql_tuned/adam/sse": "DM-DDQL",
        "double_net_ddql_tuned/adam/sse": "DN-DDQL",
        "double_head_double_buffer_ddql_tuned/adam/sse": "DDQL (double buffer)",
        "double_net_double_buffer_ddql_tuned/adam/sse": "DN-DDQL (double buffer)",
        "double_head_ddql_tuned_double_rr/adam/sse": "DDQL (RR=1/4)",
        "double_net_ddql_tuned_double_rr/adam/sse": "DN-DDQL (RR=1/4)",
    }  # needs to have elements for the things in algorithms

    plots_to_have = [
        "Overestimation",
        "Score",
    ]

    plot_keys = {
        "Overestimation": "overestimation",
        "Score": "mean",
    }

    # Aesthetics
    if args.overestimation_11:
        bar_width = 0.85  # Prevents bars from becoming excessively wide
        xtick_rot = 90
        xtick_ha = "right"  # Aligns the rotated labels cleanly
        title_fs = 18
        ylabel_fs = 16
        ytick_fs = 13
        xtick_fs = 13  # X-axis tick font size
        xlim_pad_left = -0.75  # Tighter left padding
        xlim_pad_right = 0.25  # Tighter right padding
        have_title = False
    else:
        bar_width = 0.8  # Matplotlib's default
        xtick_rot = 90
        xtick_ha = "center"
        title_fs = 22
        ylabel_fs = 20
        ytick_fs = 15
        xtick_fs = 12
        xlim_pad_left = -1.25
        xlim_pad_right = 0.5
        have_title = True

    os.makedirs("figs", exist_ok=True)
    for plot_type in plots_to_have:
        if args.overestimation_11:
            fig, ax = plt.subplots(figsize=(4.5, 5))
        else:
            fig, ax = plt.subplots(figsize=(11, 5.2))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if args.hns and plot_type == "Score":
            ax.set_yscale("symlog", linthresh=1)
            ax.yaxis.set_major_formatter(ScalarFormatter())

        diffs = {}
        for env in env_directories:
            env_name = env_name_preprocessor(env)
            quantities = []
            for alg in [alg1, alg2]:
                alg_score_files = generate_alg_score_files(results_dir, env, alg)
                _, alg_data = get_alg_score_data(
                    alg_score_files, key=plot_keys[plot_type]
                )
                if len(alg_data) == 0:
                    continue
                mean_data = plot_utils.mean(alg_data)
                quantity = np.mean(mean_data) if args.auc else mean_data[-1]
                if args.hns and plot_type == "Score":
                    quantity = (
                        100.0
                        * ale_utils.ale_statistics.compute_partial_hns_scores(
                            {env_name: quantity}
                        )[env_name]
                    )
                quantities.append(quantity)
            # Only compare environments where both algorithms have data
            if len(quantities) == 2:
                diffs[env] = quantities[1] - quantities[0]

        sorted_pairs = sorted(diffs.items(), key=lambda pair: pair[1])
        for (env, diff), color in zip(
            sorted_pairs, plot_common.gradient_colors(len(sorted_pairs))
        ):
            ax.bar(
                env_name_preprocessor(env),
                diff,
                color=color,
                alpha=0.6,
                width=bar_width,
            )

        # Apply dynamic font sizes and rotation
        plt.yticks(fontsize=ytick_fs)
        plt.xticks(rotation=xtick_rot, ha=xtick_ha, fontsize=xtick_fs)

        # Set labels and title with dynamic font sizing
        if (
            args.hns
            and plot_type == "Score"
            and alg2 != "double_net_ddql_tuned/adam/sse"
        ):
            ax.set_ylabel("Improvement in HNS", fontsize=ylabel_fs)
        else:
            if alg2 != "double_net_ddql_tuned/adam/sse":
                ax.set_ylabel("Increase in " + plot_type, fontsize=ylabel_fs)

        if have_title:
            if args.no_versus:
                ax.set_title(alg_names[alg2], fontsize=title_fs)
            else:
                ax.set_title(
                    alg_names[alg2] + " versus " + alg_names[alg1], fontsize=title_fs
                )

        if alg2 == "double_net_ddql_tuned/adam/sse":
            ax.tick_params(axis="y", labelleft=False)

        # Apply tighter limits for the smaller subset
        ax.set_xlim(xlim_pad_left, len(sorted_pairs) - xlim_pad_right)
        plt.tight_layout()

        # for alignment
        if args.overestimation_11:
            plt.subplots_adjust(left=0.2, right=0.995, top=0.93, bottom=0.27)
        else:
            plt.subplots_adjust(left=0.1, right=0.995, top=0.93, bottom=0.33)
        plt.savefig("figs/" + plot_type + (".png" if args.png else ".pdf"))
        plt.close(fig)
