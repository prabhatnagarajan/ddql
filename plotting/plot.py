"""Plots per-environment learning curves."""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plot_common  # Must precede pyplot, as it selects the backend
from matplotlib.ticker import FuncFormatter
from plot_common import (
    env_name_preprocessor,
    generate_alg_score_files,
    get_alg_score_data,
)
from plot_pfrl import plot_utils, pretty_utils
from plot_pfrl.formatters import (
    five_hundreds_formatter,
    millions_formatter,
    thousands_formatter,
    two_fifty_formatter,
)

# Environments whose score axis uses matplotlib's default tick labels
AUTODECIDE_ENVS = [
    "DoubleDunk-v5",
    "Pong-v5",
    "Pitfall-v5",
    "MontezumaRevenge-v5",
    "Gravitar-v5",
    "Freeway-v5",
    "Breakout-v5",
    "BankHeist-v5",
    "Amidar-v5",
    "Surround-v5",
    "Tennis-v5",
    "Boxing-v5",
    "Robotank-v5",
    "PrivateEye-v5",
    "Jamesbond-v5",
    "Berzerk-v5",
    "FishingDerby-v5",
    "IceHockey-v5",
    "Bowling-v5",
    "Asteroids-v5",
    "Tutankham-v5",
    "Venture-v5",
] + [
    "DoubleDunkNoFrameskip-v4",
    "JamesbondNoFrameskip-v4",
    "DemonAttackNoFrameskip-v4",
    "BowlingNoFrameskip-v4",
]


def get_alg_score_data_partial(score_files, key="mean"):
    """Loads the `key` curve of each run, truncated to the shortest run."""
    data_list = [pd.read_csv(score_file, delimiter="\t") for score_file in score_files]
    steps = min((scores["steps"].values for scores in data_list), key=len)
    score_list = [
        plot_common.get_column(scores, key)[: len(steps)]
        for scores in data_list
        if key in scores
    ]
    return steps, score_list


def smooth(series, window):
    return pd.Series(series).rolling(window=window, center=True, min_periods=1).mean()


def self_clip_ci(data, plot_type):
    if plot_type == "Overestimation":
        return np.clip(data, 0, 5)
    return data


def self_clip(data, plot_type):
    if plot_type == "Overestimation":
        return np.clip(data, -20, 25)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plot-indie-curves", action="store_true", help="Plot individual curves."
    )
    parser.add_argument(
        "--plot-partial",
        action="store_true",
        help="Plot truncated curves (in case some data is missing).",
    )
    parser.add_argument(
        "--png", action="store_true", help="Whether to use a png file for plots"
    )
    parser.add_argument(
        "--ablation-11", action="store_true", help="Use the ablation-11 environments."
    )
    parser.add_argument(
        "--omit-axes", action="store_true", help="Whether or not to omit labeling axes"
    )
    parser.add_argument(
        "--omit-y-axis",
        action="store_true",
        help="Whether or not to omit labeling y-axis",
    )
    parser.add_argument(
        "--omit-x-axis",
        action="store_true",
        help="Whether or not to omit labeling x-axis",
    )
    parser.add_argument(
        "--force-x-axis",
        action="store_true",
        help="Whether or not to force labeling x-axis",
    )
    parser.add_argument("--separate-legend", action="store_true")
    parser.add_argument("--vertical-legend", action="store_true")
    # optional params
    parser.add_argument(
        "--label-mod", default=4, type=int, help="The frequency of listing the y-axis"
    )
    parser.add_argument(
        "--smooth-window",
        default=1,
        type=int,
        help="The range to summarize when plotting curves",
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

    algorithms = [
        "double_dqn_tuned/adam/sse",
        "double_head_ddql_tuned/adam/sse",
        "double_net_ddql_tuned/adam/sse",
        "mlp_ddql_tuned/adam/sse",
        #    "double_head_ddql_tuned_double_rr/adam/sse",
        #    "double_net_ddql_tuned_double_rr/adam/sse",
        #    "double_net_ddql_tuned_ablate_target/adam/sse",
        #    "double_net_ddql_tuned_ablate_target_ablate_init/adam/sse",
        #    "double_head_double_dqn_tuned/adam/sse",
        #    "double_net_double_dqn_tuned/adam/sse",
        #    "double_head_double_buffer_ddql_tuned/adam/sse",
        #    "double_net_double_buffer_ddql_tuned/adam/sse",
    ]
    alg_names = {
        "double_dqn_tuned/adam/sse": "Double DQN",
        "double_head_ddql_tuned/adam/sse": "DDQL",
        "mlp_ddql_tuned/adam/sse": "DM-DDQL",
        "double_net_ddql_tuned/adam/sse": "DN-DDQL",
        "double_head_double_dqn_tuned/adam/sse": r"$\text{DDQL}_{\text{Double DQN}}$",
        "double_net_double_dqn_tuned/adam/sse": r"$\text{DN-DDQL}_{\text{Double DQN}}$",
        "double_head_ddql_tuned_double_rr/adam/sse": "DDQL (RR=1/4)",
        "double_net_ddql_tuned_double_rr/adam/sse": "DN-DDQL (RR=1/4)",
        "double_head_double_buffer_ddql_tuned/adam/sse": "DDQL (double buffer)",
        "double_net_double_buffer_ddql_tuned/adam/sse": "DN-DDQL (double buffer)",
        "double_net_ddql_tuned_ablate_target/adam/sse": "DN-DDQL (short target)",
        "double_net_ddql_tuned_ablate_target_ablate_init/adam/sse": "DN-DDQL (short target, ablate init)",
    }  # needs to have elements for the things in algorithms

    alg_colors = {
        "double_dqn_tuned/adam/sse": "blue",  # blue
        "double_head_ddql_tuned/adam/sse": "#E67E22",  # orange
        "mlp_ddql_tuned/adam/sse": "#1abc9c",  # turquoise
        "double_net_ddql_tuned/adam/sse": "fuchsia",  # magenta
        "double_head_double_dqn_tuned/adam/sse": "#2c3e50",  # midnight blue
        "double_net_double_dqn_tuned/adam/sse": "#6f1e51",  # Dutch palette (magenta purple)
        "double_head_double_buffer_ddql_tuned/adam/sse": "#686de0",  # Exodus fruit
        "double_net_double_buffer_ddql_tuned/adam/sse": "#130f40",  # Deep Cove (aussie palette)
        "double_head_ddql_tuned_double_rr/adam/sse": "#3dc1d3",  # Blue curacao (Russian Palette)
        "double_net_ddql_tuned_double_rr/adam/sse": "#eaB543",  # Honey glow (indian palette)
        "double_net_ddql_tuned_ablate_target/adam/sse": "#e84118",  # Red
        "double_net_ddql_tuned_ablate_target_ablate_init/adam/sse": "#44bd32",  # Green
    }  # https://matplotlib.org/stable/gallery/color/named_colors.html

    plots_to_have = [
        "Overestimation",
        "Score",
    ]

    plot_keys = {
        "Overestimation": "overestimation",
        "Score": "mean",
    }

    if args.ablation_11:
        env_directories = [
            env for env in env_directories if env in plot_common.ABLATION_11
        ]

    os.makedirs("figs", exist_ok=True)
    num_total_envs = len(env_directories)
    for env_num, env in enumerate(env_directories):
        env_algs = [
            alg
            for alg in algorithms
            if os.path.isdir(os.path.join(results_dir, env, alg))
        ]
        if not env_algs:
            print(f"Skipping {env}: no results for any of {algorithms}")
            continue
        for plot_type in plots_to_have:
            plt.clf()
            plt.gca().xaxis.set_major_formatter(FuncFormatter(millions_formatter))
            # Remove the borders
            plt.gca().spines["top"].set_visible(False)
            plt.gca().spines["right"].set_visible(False)
            plt.ticklabel_format(
                style="plain",
                axis="y",
            )
            # x-axis
            if (
                args.force_x_axis
                or env_num >= num_total_envs - 4
                and not args.omit_axes
                and not args.omit_x_axis
            ):
                plt.xlabel("Steps", fontsize=25)
            if (
                env_num % args.label_mod == 0
                and not args.omit_axes
                and not args.omit_y_axis
            ):
                plt.ylabel(plot_type, fontsize=25)

            if plot_type == "Score":
                if env in [
                    "Alien-v5",
                ]:
                    plt.gca().yaxis.set_major_formatter(
                        FuncFormatter(two_fifty_formatter)
                    )
                elif env in [
                    "Enduro-v5",
                    "Assault-v5",
                ]:
                    plt.gca().yaxis.set_major_formatter(
                        FuncFormatter(five_hundreds_formatter)
                    )
                elif env not in AUTODECIDE_ENVS:
                    plt.gca().yaxis.set_major_formatter(
                        FuncFormatter(thousands_formatter)
                    )
            if plot_type == "Overestimation":
                plt.axhline(y=0, color="black", linestyle="--")
            for alg in env_algs:
                alg_score_files = generate_alg_score_files(results_dir, env, alg)
                if not alg_score_files:
                    print(f"{alg} has no data for {env}")
                    continue
                load_data = (
                    get_alg_score_data_partial
                    if args.plot_partial
                    else get_alg_score_data
                )
                steps, alg_data = load_data(alg_score_files, key=plot_keys[plot_type])

                if len(alg_data) < 5:
                    print(f"{alg} has {len(alg_data)} data points for {env}")
                if len(alg_data) == 0:
                    continue

                mean_data = smooth(
                    self_clip(plot_utils.mean(alg_data), plot_type), args.smooth_window
                ).values
                color = alg_colors[alg]
                plt.plot(steps, mean_data, label=alg_names[alg], color=color)
                if args.plot_indie_curves:
                    for data in alg_data:
                        individual_data = smooth(
                            self_clip(data, plot_type), args.smooth_window
                        )
                        plt.plot(steps, individual_data.values, color=color, alpha=0.15)
                elif len(alg_data) > 1:
                    smoothed_data = [
                        smooth(data, args.smooth_window) for data in alg_data
                    ]
                    ci_increment = self_clip_ci(
                        plot_utils.compute_confidence_increment(smoothed_data),
                        plot_type,
                    )
                    plt.fill_between(
                        steps,
                        mean_data - ci_increment,
                        mean_data + ci_increment,
                        alpha=0.15,
                        edgecolor=color,
                        facecolor=color,
                    )
            plt.xticks(fontsize=20)
            plt.yticks(fontsize=20)
            if not args.separate_legend:
                plt.legend(loc="best", fontsize=18, frameon=False)

            plt.title(
                pretty_utils.insert_space_before_capital(env_name_preprocessor(env)),
                fontsize=25,
            )
            plot_file = ".png" if args.png else ".pdf"
            fig_fname = (
                "figs/"
                + env_name_preprocessor(env)
                + "_"
                + pretty_utils.remove_spaces(plot_type)
                + plot_file
            )
            plt.tight_layout()
            plt.savefig(fig_fname)
            print(f"Saved a figure as {fig_fname}")
    if args.separate_legend:
        plot_common.create_legend_figure(
            algorithms, alg_names, alg_colors, args.vertical_legend
        )
