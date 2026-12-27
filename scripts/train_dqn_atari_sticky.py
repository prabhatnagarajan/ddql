import argparse
import copy
import inspect
import json
import logging
import os

import numpy as np
import pfrl
import torch
from pfrl import explorers, replay_buffers, utils

from ddql import atari_wrappers, common, experiments, gym_wrappers
from ddql.double_q_funcs import (
    construct_q_func,
    construct_shared_conv_double_mlp_q_func,
)


def compare_q_values_random_obs(q_func):
    mock_obs = np.random.rand(1, 4, 84, 84).astype(np.float32)
    with torch.no_grad():
        double_q_values = q_func(torch.from_numpy(mock_obs))
        q1 = double_q_values.q1
        q2 = double_q_values.q2
        return torch.allclose(q1.q_values, q2.q_values)


def get_update_interval(agent):
    return {
        "double_dqn_tuned_half_rr": 8,
        "double_head_ddql_tuned": 8,
        "mlp_ddql_tuned": 8,  # shared conv, separate MLP heads; same recipe as double_head_ddql_tuned
        "double_head_ddql_tuned_ablate_init": 8,
        "double_head_double_dqn_tuned": 8,
        "double_net_ddql_tuned": 8,
        "double_net_double_dqn_tuned": 8,
        "double_net_ddql_tuned_ablate_init": 8,
        "double_net_double_buffer_ddql_tuned": 8,
        "double_head_double_buffer_ddql_tuned": 8,
        "double_net_simul_ddql": 8,  # simultaneous updates do halve them to make them comparable.
        "double_head_simul_ddql": 8,
        "double_net_ddql_short": 8,
        "double_head_ddql_tuned_ablate_target": 8,  # same as double_head_ddql_tuned
        "double_net_ddql_tuned_ablate_target": 8,  # same as double_net_ddql_tuned
        "double_head_ddql_tuned_ablate_target_ablate_init": 8,  # same as double_head_ddql_tuned
        "double_net_ddql_tuned_ablate_target_ablate_init": 8,  # same as double_net_ddql_tuned
    }.get(agent, 4)


def single_shared_bias_or_not(agent):
    return {
        "double_dqn_tuned": True,
        "double_dqn_tuned_half_rr": True,
        "double_head_ddql_tuned": True,
        "mlp_ddql_tuned": True,  # shared conv, separate MLP heads; same recipe as double_head_ddql_tuned
        "double_head_ddql_tuned_double_rr": True,
        "double_head_ddql_tuned_ablate_init": True,
        "double_head_double_dqn_tuned": True,
        "double_net_ddql_tuned": True,
        "double_net_ddql_tuned_double_rr": True,
        "double_net_double_dqn_tuned": True,
        "double_net_ddql_tuned_ablate_init": True,
        "double_net_double_buffer_ddql_tuned": True,
        "double_head_double_buffer_ddql_tuned": True,
        "double_head_ddql_tuned_ablate_target": True,  # same as double_head_ddql_tuned
        "double_net_ddql_tuned_ablate_target": True,  # same as double_net_ddql_tuned
        "double_head_ddql_tuned_ablate_target_ablate_init": True,  # same as double_head_ddql_tuned
        "double_net_ddql_tuned_ablate_target_ablate_init": True,  # same as double_net_ddql_tuned
    }.get(agent, False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--agent", type=str, default="double_dqn_tuned", choices=common.agent_choices
    )
    parser.add_argument("--loss", type=str, default="sse", choices=["huber", "sse"])
    parser.add_argument(
        "--env",
        type=str,
        default="ALE/Breakout-v5",
        help="OpenAI Atari domain to perform algorithm on.",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="results",
        help=(
            "Directory path to save output files."
            " If it does not exist, it will be created."
        ),
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed [0, 2 ** 31)")
    parser.add_argument(
        "--gpu", type=int, default=0, help="GPU to use, set to -1 if no GPU."
    )
    parser.add_argument("--demo", action="store_true", default=False)
    parser.add_argument("--load-pretrained", action="store_true", default=False)
    parser.add_argument(
        "--pretrained-type", type=str, default="best", choices=["best", "final"]
    )
    parser.add_argument("--load", type=str, default=None)
    parser.add_argument(
        "--log-level",
        type=int,
        default=20,
        help="Logging level. 10:DEBUG, 20:INFO etc.",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        default=False,
        help="Render env states in a GUI window.",
    )
    parser.add_argument(
        "--monitor",
        action="store_true",
        default=False,
        help=(
            "Monitor env. Videos and additional information are saved as output files."
        ),
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=5 * 10**7,
        help="Total number of timesteps to train the agent.",
    )
    parser.add_argument(
        "--replay-start-size",
        type=int,
        default=5 * 10**4,
        help="Minimum replay buffer size before performing gradient updates.",
    )
    parser.add_argument("--eval-n-steps", type=int, default=125000)
    parser.add_argument("--eval-interval", type=int, default=250000)
    parser.add_argument("--n-best-episodes", type=int, default=30)
    args = parser.parse_args()

    logging.basicConfig(level=args.log_level)

    # Set a random seed used in PFRL.
    utils.set_random_seed(args.seed)

    # Set different random seeds for train and test envs.
    train_seed = args.seed
    test_seed = 2**31 - 1 - args.seed

    args.outdir = pfrl.experiments.prepare_output_dir(args, args.outdir)
    print(f"Output files are saved in {args.outdir}")

    def make_env(test, eval_epsilon=0.001):
        full_action_space = True
        if "min_action" in args.agent:
            full_action_space = False
        # Use different random seeds for train and test envs
        env_seed = test_seed if test else train_seed
        env = atari_wrappers.wrap_deepmind(
            atari_wrappers.make_atari_sticky(
                args.env, full_action_space=full_action_space
            ),
            episode_life=False,
            clip_rewards=not test,
        )
        env = gym_wrappers.SeedWrapper(env, env_seed)
        if test:
            # Randomize actions like epsilon-greedy in evaluation as well
            env = pfrl.wrappers.RandomizeAction(env, eval_epsilon)
        if args.monitor:
            env = pfrl.wrappers.Monitor(
                env, args.outdir, mode="evaluation" if test else "training"
            )
        if args.render:
            env = pfrl.wrappers.Render(env)
        return env

    env = make_env(test=False)
    eval_env = make_env(test=True)

    n_actions = env.action_space.n

    single_shared_bias = single_shared_bias_or_not(args.agent)
    if "tuned" in args.agent:
        assert single_shared_bias

    is_double_net = "double_net" in args.agent
    is_double_head = "double_head" in args.agent
    # shared convolutions, separate MLP heads (both fully connected layers split)
    is_mlp_split = "mlp_ddql" in args.agent

    if is_double_net:
        q_func = construct_q_func(
            env,
            None,
            n_actions,
            True,
            None,
            single_shared_bias=single_shared_bias,
            hidden_activation=torch.nn.functional.relu,
            agent=args.agent,
        )
        if args.agent in [
            "double_net_ddql_init",
            "double_net_ddql_tuned",
            "double_net_double_dqn_tuned",
            "double_net_double_buffer_ddql_tuned",
            "double_net_ddql_tuned_ablate_target",
        ] and not args.agent in [
            "double_net_ddql_tuned_ablate_init",
            "double_net_ddql_tuned_ablate_target_ablate_init",
        ]:
            assert not compare_q_values_random_obs(q_func)
            q_func.q1 = copy.deepcopy(q_func.q2)
            assert compare_q_values_random_obs(q_func)
    elif is_double_head:
        q_func = construct_q_func(
            env,
            None,
            n_actions,
            False,
            2,
            single_shared_bias=single_shared_bias,
            hidden_activation=torch.nn.functional.relu,
            agent=args.agent,
        )
        if args.agent in [
            "double_head_ddql_init",
            "double_head_double_dqn_init",
            "double_head_ddql_tuned",
            "double_head_double_dqn_tuned",
            "double_head_double_buffer_ddql_tuned",
            "double_head_ddql_tuned_ablate_target",
        ] and not args.agent in [
            "double_head_ddql_tuned_ablate_init",
            "double_head_ddql_tuned_ablate_target_ablate_init",
        ]:
            assert not compare_q_values_random_obs(q_func)
            q_func.heads[0] = copy.deepcopy(q_func.heads[1])
            assert compare_q_values_random_obs(q_func)
    elif is_mlp_split:
        q_func = construct_shared_conv_double_mlp_q_func(
            env,
            n_actions,
            num_heads=2,
            single_shared_bias=single_shared_bias,
            hidden_activation=torch.nn.functional.relu,
        )
        # Start both heads identical (as double_head_ddql_tuned does), unless ablating the init.
        if "ablate_init" not in args.agent:
            assert not compare_q_values_random_obs(q_func)
            q_func.heads[0] = copy.deepcopy(q_func.heads[1])
            assert compare_q_values_random_obs(q_func)
    else:
        q_func = construct_q_func(
            env,
            None,
            n_actions,
            False,
            1,
            single_shared_bias=single_shared_bias,
            hidden_activation=torch.nn.functional.relu,
            agent=args.agent,
        )

    # Use the same hyper parameters as https://arxiv.org/abs/1710.02298, https://arxiv.org/abs/2108.13264,
    # and https://github.com/google/dopamine/blob/master/dopamine/jax/agents/dqn/configs/dqn.gin
    opt = torch.optim.Adam(q_func.parameters(), 6.25e-5, eps=1.5 * 10**-4)

    buffer_size = 5 * 10**5 if "double_buffer" in args.agent else 10**6
    rbuf = replay_buffers.ReplayBuffer(buffer_size)

    explorer = explorers.LinearDecayEpsilonGreedy(
        start_epsilon=1.0,
        end_epsilon=0.01,
        decay_steps=10**6,
        random_action_func=lambda: np.random.randint(n_actions),
    )

    def phi(x):
        # Feature extractor
        return np.asarray(x, dtype=np.float32) / 255

    agent_class = common.parse_agent(args.agent)

    if "tuned" in args.agent and "ablate_target" not in args.agent:
        base_tgt_update_freq = 2500 * 3
    else:
        base_tgt_update_freq = 2500

    update_interval = get_update_interval(args.agent)
    indie_net_grad_update_freq = (
        update_interval * 2
        if args.agent
        in ["double_net_double_dqn", "double_net_ddql", "double_net_ddql_init"]
        else update_interval
    )
    target_update_interval = base_tgt_update_freq * indie_net_grad_update_freq

    unrestricted_arg_dict = {
        "q_function": q_func,
        "optimizer": opt,
        "replay_buffer": rbuf,
        "gpu": args.gpu,
        "gamma": 0.99,
        "explorer": explorer,
        "replay_start_size": args.replay_start_size,
        "target_update_interval": target_update_interval,
        "clip_delta": args.loss == "huber",
        "update_interval": update_interval,
        "batch_accumulator": "sum",
        "phi": phi,
        "log_stats": True,
        "eval_interval": args.eval_interval,
        "outdir": args.outdir,
    }

    arg_dict = {
        arg: unrestricted_arg_dict[arg]
        for arg in inspect.getfullargspec(agent_class.__init__).args
        if arg in unrestricted_arg_dict
    }

    agent = agent_class(**arg_dict)

    if args.load or args.load_pretrained:
        # either load or load_pretrained must be false
        assert not args.load or not args.load_pretrained
        if args.load:
            agent.load(args.load)
        else:
            agent.load(
                utils.download_model("DQN", args.env, model_type=args.pretrained_type)[
                    0
                ]
            )

    def reward_phi(x):
        return np.sign(x)

    if args.demo:
        eval_stats = experiments.eval_performance(
            env=eval_env,
            agent=agent,
            n_steps=args.eval_n_steps,
            n_episodes=None,
            discount=agent.gamma,
            reward_phi=reward_phi,
        )
        print(
            "n_episodes: {} mean: {} median: {} stdev {}".format(
                eval_stats["episodes"],
                eval_stats["mean"],
                eval_stats["median"],
                eval_stats["stdev"],
            )
        )
    else:
        experiments.train_agent_with_evaluation(
            agent=agent,
            env=env,
            steps=args.steps,
            eval_n_steps=args.eval_n_steps,
            eval_n_episodes=None,
            eval_interval=args.eval_interval,
            outdir=args.outdir,
            save_best_so_far_agent=True,
            discount=agent.gamma,
            reward_phi=reward_phi,
            eval_env=eval_env,
            eval_during_episode=True,
        )

        dir_of_best_network = os.path.join(args.outdir, "best")
        agent.load(dir_of_best_network)

        # run 30 evaluation episodes, each capped at 30 mins of play
        stats = experiments.evaluator.eval_performance(
            env=eval_env,
            agent=agent,
            n_steps=None,
            n_episodes=args.n_best_episodes,
            discount=agent.gamma,
            reward_phi=reward_phi,
            max_episode_len=27000,
            logger=None,
        )
        with open(os.path.join(args.outdir, "bestscores.json"), "w") as f:
            json.dump(stats, f)
        print("The results of the best scoring network:")
        for stat in stats:
            print(str(stat) + ":" + str(stats[stat]))


if __name__ == "__main__":
    main()
