"""Plots human-normalized score curves aggregated over environments."""

import argparse
import os
import sys

import ale_utils
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plot_common  # Must precede pyplot, as it selects the backend
from iqm import aggregate_iqm, get_interval_estimates
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from plot_common import NUM_EVALS, env_name_preprocessor, generate_alg_score_files
from plot_pfrl import pretty_utils
from plot_pfrl.atari_plot_constants import ATARI_10
from plot_pfrl.formatters import millions_formatter, pct_formatter


def load_raw_score_data(score_files):
    """
    Loads data without filtering by length immediately.
    Returns list of (steps_array, score_series).
    """
    data = []
    for score_file in score_files:
        try:
            scores = pd.read_csv(score_file, delimiter="\t")
            # Check if empty or malformed
            if "steps" in scores and "mean" in scores:
                data.append((scores["steps"].values, scores["mean"]))
        except Exception as e:
            print(f"Error reading {score_file}: {e}")
    return data


def compute_hns_env_scores(env, scores):
    # scores should be a numpy array
    env_clean = env_name_preprocessor(env)
    if env_clean not in ale_utils.basics.ATARI_57:
        # Fallback or skip if env not recognized in normalization table
        return scores
    normalized_scores = np.array(
        [
            ale_utils.ale_statistics.compute_partial_hns_scores({env_clean: score})[
                env_clean
            ]
            for score in scores
        ]
    )
    return normalized_scores


def optimize_data_configuration(raw_data, algs, envs, mode="none"):
    """
    Analyzes the loaded raw_data to find the optimal subset of envs/seeds/length
    based on the requested mode.

    raw_data structure: dict[alg][env] = list of (steps, scores) tuples
    """

    # Pre-calculate available lengths for every seed
    # meta[env][alg] = [length_seed_1, length_seed_2, ...]
    meta = {}
    all_lengths = set()

    for env in envs:
        meta[env] = {}
        for alg in algs:
            meta[env][alg] = []
            if env in raw_data[alg]:
                for steps, _ in raw_data[alg][env]:
                    l = len(steps)
                    meta[env][alg].append(l)
                    all_lengths.add(l)

    sorted_lengths = sorted(list(all_lengths))

    best_config = {
        "envs": envs,
        "min_seeds": 0,
        "length": NUM_EVALS,
    }

    def count_valid_seeds(target_length):
        """For each env, the number of long enough seeds that every alg has."""
        return {
            env: min(sum(l >= target_length for l in meta[env][alg]) for alg in algs)
            for env in envs
        }

    def solve_max_seeds_envs(target_length):
        """
        For a fixed length, find subset of envs and seed count K
        that maximizes (K * |Envs|).
        """
        # 1. Determine max valid seeds for each env across ALL algs
        env_valid_counts = count_valid_seeds(target_length)

        # 2. Optimization: Iterate through possible seed counts k
        possible_k = set(env_valid_counts.values()) - {0}

        best_sub_score = -1
        best_sub_k = 0
        best_sub_envs = []

        if not possible_k:
            return [], 0, 0

        for k in possible_k:
            # Envs that support at least k seeds
            supporting_envs = [e for e, count in env_valid_counts.items() if count >= k]
            # Metric: Seeds * Envs
            metric = k * len(supporting_envs)
            if metric > best_sub_score:
                best_sub_score = metric
                best_sub_k = k
                best_sub_envs = supporting_envs

        return best_sub_envs, best_sub_k, best_sub_score

    print(f"Optimizing data selection (Mode: {mode})...")

    if mode == "none":
        # Default: Intersection of all envs, min seeds, max length (usually 200)
        target_len = NUM_EVALS
        min_seeds = min(count_valid_seeds(target_len).values())

        best_config["envs"] = envs
        best_config["min_seeds"] = min_seeds
        best_config["length"] = target_len
        print(
            f"Standard Mode: Using all {len(envs)} envs with {min_seeds} seeds (Length {target_len})."
        )

    elif mode == "max_full":
        # Option 1: Fix length 200, maximize Seeds * Envs
        target_len = NUM_EVALS
        best_envs, best_k, _ = solve_max_seeds_envs(target_len)
        best_config["envs"] = best_envs
        best_config["min_seeds"] = best_k
        best_config["length"] = target_len
        print(
            f"Option 1: Optimal set is {len(best_envs)} envs with {best_k} seeds (Length {target_len})."
        )

    elif mode == "max_partial":
        # Option 2: Maximize Length * Seeds * Envs
        global_best_metric = -1

        for l in sorted_lengths:
            if l < 1:
                continue

            sub_envs, sub_k, sub_metric = solve_max_seeds_envs(l)

            # Metric: Length * (Seeds * Envs)
            total_volume = l * sub_metric

            if total_volume > global_best_metric:
                global_best_metric = total_volume
                best_config["envs"] = sub_envs
                best_config["min_seeds"] = sub_k
                best_config["length"] = l
    elif mode in ("max_envs_partial", "max_envs_full"):
        # Option 3: Maximize Number of Envs first, then Volume
        min_length = NUM_EVALS if mode == "max_envs_full" else 1
        candidates = []

        for l in sorted_lengths:
            if l < min_length:
                continue

            # Find the MAXIMUM possible environments (even if seeds=1)
            env_valid_counts = count_valid_seeds(l)
            valid_envs = [e for e, c in env_valid_counts.items() if c > 0]
            if not valid_envs:
                continue

            # Given we want THESE envs, determine max K (weakest link)
            current_k = min(env_valid_counts[e] for e in valid_envs)
            candidates.append({"envs": valid_envs, "min_seeds": current_k, "length": l})

        if candidates:
            # Primary = number of envs, Secondary = volume
            best_config = max(
                candidates,
                key=lambda c: (
                    len(c["envs"]),
                    c["length"] * c["min_seeds"] * len(c["envs"]),
                ),
            )
            print(
                f"Option 3: Prioritizing Envs. Found {len(best_config['envs'])} envs at Length {best_config['length']} with {best_config['min_seeds']} seeds."
            )
        else:
            print(f"No valid data found for {mode}.")
    elif mode == "max_seeds_all_envs":
        # Option 4: Use all supplied Envs, Fixed length 200, Maximize seeds PER algorithm independently
        target_len = NUM_EVALS
        best_config["envs"] = envs
        best_config["length"] = target_len

        seeds_per_alg = {}
        for alg in algs:
            # Find min seeds for THIS alg across ALL envs
            alg_min = float("inf")
            for env in envs:
                cnt = sum(1 for l in meta[env][alg] if l >= target_len)
                alg_min = min(alg_min, cnt)
            seeds_per_alg[alg] = alg_min

        best_config["min_seeds"] = seeds_per_alg
        print(
            f"Option 4 (Max Seeds per Alg): Using all {len(envs)} envs. Seeds per alg: {seeds_per_alg}"
        )
    return best_config


def process_data_for_plotting(raw_data, config, algs):
    """
    Slices the raw data according to the config and computes HNS.
    Returns: alg_env_hns_data structure
    """
    envs = config["envs"]
    min_seeds = config["min_seeds"]
    length = config["length"]

    env_alg_score_normalized_data = {}

    for alg in algs:
        env_alg_score_normalized_data[alg] = {}

        # Determine specific seed limit for this algorithm
        if isinstance(min_seeds, dict):
            current_alg_min_seeds = min_seeds.get(alg, 0)
        else:
            current_alg_min_seeds = min_seeds

        for env in envs:
            # Collect valid seeds
            raw_list = raw_data[alg].get(env, [])
            valid_seeds_data = [
                scores.iloc[:length]
                for steps, scores in raw_list
                if len(steps) >= length
            ]

            # Take exactly min_seeds
            if len(valid_seeds_data) < current_alg_min_seeds:
                print(
                    f"Warning: {alg} on {env} has {len(valid_seeds_data)} seeds, expected {current_alg_min_seeds}"
                )

            selected_seeds = valid_seeds_data[:current_alg_min_seeds]

            normalized_scores_list = []
            for seed_scores in selected_seeds:
                norm_scores = compute_hns_env_scores(env, seed_scores.values)
                normalized_scores_list.append(pd.Series(norm_scores))

            # Create a dummy steps array for the x-axis (0 to length)
            # ideally use real steps from first seed
            stats_steps = np.arange(length)  # Fallback / Placeholder
            if len(raw_list) > 0:
                stats_steps = raw_list[0][0][:length]

            env_alg_score_normalized_data[alg][env] = (
                stats_steps,
                normalized_scores_list,
            )

    return env_alg_score_normalized_data


def compute_all_alg_hns_curves(alg_env_hns_data):
    algs = alg_env_hns_data.keys()
    alg_aggregated_hns_curves = {}
    for alg in algs:
        aggregated_hns_curves = []
        envs = alg_env_hns_data[alg].keys()
        for env in envs:
            seeds = len(alg_env_hns_data[alg][env][1])
            for seed in range(seeds):
                aggregated_hns_curves.append(alg_env_hns_data[alg][env][1][seed].values)
        alg_aggregated_hns_curves[alg] = aggregated_hns_curves
    return alg_aggregated_hns_curves


def env_hns_curves(env_hns_data, seeds):
    hns_curves = []
    for env in env_hns_data.keys():
        env_hns_curves_for_seeds = []
        for seed in range(seeds):
            # Safe access just in case
            if seed < len(env_hns_data[env][1]):
                env_hns_curves_for_seeds.append(env_hns_data[env][1][seed].values)
        if env_hns_curves_for_seeds:
            hns_curves.append(np.mean(np.array(env_hns_curves_for_seeds), axis=0))
    return hns_curves


def np_array_iqm(curves, axis=0):
    curves = np.sort(curves, axis=axis)
    num_datapoints = curves.shape[axis]
    lower_idx = int(np.floor(num_datapoints * 0.25))
    upper_idx = int(np.ceil(num_datapoints * 0.75))
    slicer = [slice(None)] * curves.ndim
    slicer[axis] = slice(lower_idx, upper_idx)
    interquartile_curves = curves[tuple(slicer)]
    iqm = np.mean(interquartile_curves, axis=axis)
    return iqm


# Algorithm -> (baseline whose peak IQM it is compared to, label, color)
SAMPLE_EFFICIENCY_MARKERS = {
    "ib_iqn": ("iqn", " IB-IQN($n$)\n time to IQN \n Max Score", "#808000"),
    "meanres_implicit_rdq/adam/sse": (
        "dqn/adam/sse",
        " IB-DQN($n$)\n time to DQN \n Max Score",
        "gray",
    ),
}


def plot_sample_efficiency_marker(steps, curve, target, label, color):
    """Marks the first step at which `curve` reaches `target`, if it does."""
    reached = np.flatnonzero(np.asarray(curve) >= target)
    if len(reached) == 0:
        return
    step = steps[reached[0]]
    print(step)
    plt.axvline(x=step, color=color, linestyle="--", alpha=0.5)
    plt.text(
        x=step,
        y=0.02,
        s=label,
        color=color,
        va="bottom",
        ha="left",
        fontsize=14,
        multialignment="left",
        linespacing=1.2,
        transform=plt.gca().get_xaxis_transform(),  # y is a fraction of the axis height
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--png", action="store_true", help="Whether to use a png file for plots"
    )
    parser.add_argument(
        "--separate-legend",
        action="store_true",
        help="Whether to use a separate legend for each plot",
    )
    parser.add_argument(
        "--step-frequency", type=int, default=1, help="Frequency of steps to plot"
    )
    parser.add_argument(
        "--atari-10",
        action="store_true",
        help="Whether to plot only the Atari-10 subset of environments",
    )
    parser.add_argument("--bootstrap-reps", type=int, default=50000)
    parser.add_argument(
        "--optimization",
        type=str,
        default="none",
        choices=[
            "none",
            "max_full",
            "max_partial",
            "max_envs_partial",
            "max_seeds_all_envs",
            "max_envs_full",
        ],
        help="Which envs, seeds and curve length to use. 'none' (default) uses every env with full-length"
        " runs, as in the paper. The other modes are for incomplete results.",
    )
    parser.add_argument(
        "--show-sample-efficiency",
        action="store_true",
        help="Whether to show sample efficiency markers on the plot",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        help="The directory where all the environments are stored, e.g., all_results/ALE",
        required=True,
    )
    args = parser.parse_args()

    results_dir = args.results_dir
    all_env_directories = sorted(
        pretty_utils.get_top_level_directories(results_dir)
    )  # Environment subfolders
    if args.atari_10:
        env_directories = [
            env for env in all_env_directories if env_name_preprocessor(env) in ATARI_10
        ]
    else:
        env_directories = all_env_directories

    algorithms = [
        "double_dqn_tuned/adam/sse",
        "double_head_ddql_tuned/adam/sse",
        "mlp_ddql_tuned/adam/sse",
        "double_net_ddql_tuned/adam/sse",
    ]
    stat_types = [
        "mean",
        "median",
        "iqm",
        "mean_log_clipped",
    ]
    alg_names = {
        "double_head_ddql_tuned/adam/sse": "DDQL",
        "double_dqn_tuned/adam/sse": "Double DQN",
        "double_net_ddql_tuned/adam/sse": "DN-DDQL",
        "mlp_ddql_tuned/adam/sse": "DM-DDQL",
    }  # needs to have elements for the things in algorithms

    alg_colors = {
        "double_dqn_tuned/adam/sse": "blue",  # blue
        "double_head_ddql_tuned/adam/sse": "#E67E22",  # orange
        "double_net_ddql_tuned/adam/sse": "fuchsia",  # magenta
        "mlp_ddql_tuned/adam/sse": "#1abc9c",  # turquoise
    }  # https://matplotlib.org/stable/gallery/color/named_colors.html # TODO: ensuring mirroring

    print("Loading raw data...")
    raw_data = {}
    for alg in algorithms:
        raw_data[alg] = {}
        for env in env_directories:
            score_files = generate_alg_score_files(results_dir, env, alg)
            raw_data[alg][env] = load_raw_score_data(score_files)

    # Calculate optimal config
    config = optimize_data_configuration(
        raw_data, algorithms, env_directories, mode=args.optimization
    )
    # Safety check for min_seeds being valid
    if isinstance(config["min_seeds"], dict):
        # If dict, ensure no algorithm has 0 seeds (or warn)
        if any(v == 0 for v in config["min_seeds"].values()):
            print(
                "Warning: One or more algorithms have 0 valid seeds in the requested configuration."
            )
    elif config["min_seeds"] == 0:
        print("Error: 0 valid seeds found for the requested configuration.")
        sys.exit(1)

    print(
        f"Configuration Selected: {len(config['envs'])} Envs, Length {config['length']} Steps."
    )
    if isinstance(config["min_seeds"], dict):
        print("Seeds per algorithm:")
        for k, v in config["min_seeds"].items():
            print(f"  {k}: {v}")
    else:
        print(f"Seeds: {config['min_seeds']}")

    missing_envs = set(env_directories) - set(config["envs"])
    print(f"Excluded Envs: {missing_envs}")

    # Process data
    alg_env_hns_data = process_data_for_plotting(raw_data, config, algorithms)

    selected_envs = config["envs"]
    min_seeds = config["min_seeds"]
    num_expected_envs = len(selected_envs)

    baseline_max_hns = {}  # Peak IQM of the baselines used for sample efficiency
    os.makedirs("figs", exist_ok=True)

    for stat_type in stat_types:
        plt.clf()
        fig, ax = plt.subplots(figsize=(8, 6))
        plt.gca().xaxis.set_major_formatter(FuncFormatter(millions_formatter))
        plt.ticklabel_format(
            style="plain",
            axis="y",
        )
        plt.gca().yaxis.set_major_formatter(FuncFormatter(pct_formatter))
        plt.gca().spines["top"].set_visible(False)
        plt.gca().spines["right"].set_visible(False)
        plt.xlabel("Steps", fontsize=20)
        if stat_type in ("median", "iqm"):
            plt.ylabel("Human Normalized Score", fontsize=20)
        if stat_type == "mean_log_clipped":
            plt.ylabel("Log Clipped Human Normalized Score", fontsize=20)
        alg_hns_curves = compute_all_alg_hns_curves(alg_env_hns_data)

        for alg in algorithms:

            # Resolve seed count for this alg
            if isinstance(min_seeds, dict):
                current_alg_seeds = min_seeds.get(alg, 0)
            else:
                current_alg_seeds = min_seeds

            hns_curves_per_env = env_hns_curves(
                alg_env_hns_data[alg], current_alg_seeds
            )

            # Skip plotting if no data (seeds=0)
            if not hns_curves_per_env:
                print(f"Skipping plot for {alg} due to insufficient data.")
                continue

            assert len(hns_curves_per_env) == num_expected_envs

            aggregate_data = None
            lower_bound = None
            upper_bound = None

            if stat_type == "mean":
                aggregate_data = np.mean(np.array(hns_curves_per_env), axis=0)
            elif stat_type == "median":
                aggregate_data = np.median(np.array(hns_curves_per_env), axis=0)
            elif stat_type == "iqm":
                print(f"Computing confidence intervals for {alg}...")
                aggregate_data = np_array_iqm(np.array(alg_hns_curves[alg]), axis=0)

                if args.show_sample_efficiency:
                    if alg in ("dqn/adam/sse", "iqn"):
                        baseline_max_hns[alg] = max(aggregate_data)
                    if alg in SAMPLE_EFFICIENCY_MARKERS:
                        baseline, label, color = SAMPLE_EFFICIENCY_MARKERS[alg]
                        if baseline in baseline_max_hns:
                            steps = alg_env_hns_data[alg][selected_envs[0]][0]
                            plot_sample_efficiency_marker(
                                steps,
                                aggregate_data,
                                baseline_max_hns[baseline],
                                label,
                                color,
                            )
                # The optimization guarantees consistent seeds PER ALG across ENVS,
                # so this is a (seeds, envs, evals) array.
                seeds_envs_evals = np.swapaxes(
                    np.array(
                        [
                            [
                                seed_scores.values
                                for seed_scores in alg_env_hns_data[alg][env][1]
                            ]
                            for env in selected_envs
                        ]
                    ),
                    0,
                    1,
                )

                def iqm_func(scores):
                    return np.array(
                        [
                            aggregate_iqm(scores[..., frame])
                            for frame in range(scores.shape[-1])
                        ]
                    )

                print(f"Starting IQM bootstrap computation for algorithm: {alg}")
                _, iqm_cis = get_interval_estimates(
                    {alg: seeds_envs_evals}, iqm_func, reps=args.bootstrap_reps
                )
                print(f"Completed IQM bootstrap computation for algorithm: {alg}\n")
                lower_bound = iqm_cis[alg][0]
                upper_bound = iqm_cis[alg][1]
            elif stat_type == "mean_log_clipped":
                clipped_hns_curves = np.clip(
                    np.array(hns_curves_per_env), a_min=0.2, a_max=None
                )
                log_clipped_values = np.log2(clipped_hns_curves)
                aggregate_data = np.mean(np.array(log_clipped_values), axis=0)

            aggregate_data = 100 * aggregate_data

            # X-Axis
            steps = alg_env_hns_data[alg][selected_envs[0]][0]

            steps_plot = steps[:: args.step_frequency]
            data_plot = aggregate_data[:: args.step_frequency]

            plt.plot(
                steps_plot,
                data_plot,
                label=alg_names[alg],
                color=alg_colors[alg],
                linestyle="-",
            )
            if stat_type == "iqm":
                lower_bound = lower_bound[:: args.step_frequency]
                upper_bound = upper_bound[:: args.step_frequency]
                plt.fill_between(
                    steps_plot,
                    100 * lower_bound,
                    100 * upper_bound,
                    alpha=0.25,
                    edgecolor=alg_colors[alg],
                    facecolor=alg_colors[alg],
                )

        plt.xticks(fontsize=15)
        plt.yticks(fontsize=12)
        if not args.separate_legend:
            legend_handles = [
                Patch(facecolor=alg_colors[alg], edgecolor="none", label=alg_names[alg])
                for alg in algorithms
            ]
            plt.legend(
                handles=legend_handles, loc="best", fontsize=23, frameon=False, ncol=1
            )
        else:
            plot_common.create_legend_figure(algorithms, alg_names, alg_colors, False)

        plot_title = stat_type.upper() if stat_type == "iqm" else stat_type.capitalize()
        plt.title(plot_title, fontsize=23)
        plot_file = ".png" if args.png else ".pdf"

        opt_suffix = f"_{args.optimization}" if args.optimization != "none" else ""
        fig_fname = "figs/" + stat_type + "_" + "hns" + opt_suffix + plot_file

        plt.tight_layout()
        plt.subplots_adjust(left=0.11, right=0.99, top=0.93, bottom=0.15)
        plt.savefig(fig_fname)
        print(f"Saved a figure as {fig_fname}")
