"""This file is forked from PFRL."""

from collections.abc import Callable, Sequence
from logging import Logger, getLogger
from typing import Any

import pfrl
import torch
from pfrl.explorer import Explorer
from pfrl.utils import evaluating
from pfrl.utils.batch_states import batch_states
from pfrl.utils.recurrent import pack_and_forward

from ddql.agents import dqn


class DoubleDQN(dqn.DQN):
    """Double DQN.

    See: http://arxiv.org/abs/1509.06461.
    """

    def __init__(
        self,
        q_function: torch.nn.Module,
        optimizer: torch.optim.Optimizer,  # type: ignore  # somehow mypy complains
        replay_buffer: pfrl.replay_buffer.AbstractReplayBuffer,
        gamma: float,
        explorer: Explorer,
        gpu: int | None = None,
        replay_start_size: int = 50000,
        minibatch_size: int = 32,
        update_interval: int = 1,
        target_update_interval: int = 10000,
        clip_delta: bool = True,
        phi: Callable[[Any], Any] = lambda x: x,
        target_update_method: str = "hard",
        soft_update_tau: float = 1e-2,
        n_times_update: int = 1,
        batch_accumulator: str = "mean",
        episodic_update_len: int | None = None,
        logger: Logger = getLogger(__name__),
        batch_states: Callable[
            [Sequence[Any], torch.device, Callable[[Any], Any]], Any
        ] = batch_states,
        recurrent: bool = False,
        max_grad_norm: float | None = None,
        reset_optimizer: bool = False,
        outdir: str | None = None,
        log_stats: bool = False,
    ):
        self.log_stats = log_stats
        super().__init__(
            q_function,
            optimizer,
            replay_buffer,
            gamma,
            explorer,
            gpu,
            replay_start_size,
            minibatch_size,
            update_interval,
            target_update_interval,
            clip_delta,
            phi,
            target_update_method,
            soft_update_tau,
            n_times_update,
            batch_accumulator,
            episodic_update_len,
            logger,
            batch_states,
            recurrent,
            max_grad_norm,
            reset_optimizer,
            outdir,
        )

    def _compute_target_values(self, exp_batch):
        batch_next_state = exp_batch["next_state"]

        with evaluating(self.model):
            if self.recurrent:
                next_qout, _ = pack_and_forward(
                    self.model,
                    batch_next_state,
                    exp_batch["next_recurrent_state"],
                )
            else:
                next_qout = self.model(batch_next_state)

        if self.recurrent:
            target_next_qout, _ = pack_and_forward(
                self.target_model,
                batch_next_state,
                exp_batch["next_recurrent_state"],
            )
        else:
            target_next_qout = self.target_model(batch_next_state)

        next_q_max = target_next_qout.evaluate_actions(next_qout.greedy_actions)

        batch_rewards = exp_batch["reward"]
        batch_terminal = exp_batch["is_state_terminal"]
        discount = exp_batch["discount"]

        return batch_rewards + discount * (1.0 - batch_terminal) * next_q_max

    def get_statistics(self):
        ret_val = [
            ("average_q", dqn._mean_or_nan(self.q_record)),
            ("std_q", dqn._std_or_nan(self.q_record)),
            ("average_loss", dqn._mean_or_nan(self.loss_record)),
            ("cumulative_steps", self.cumulative_steps),
            ("n_updates", self.optim_t),
            ("rlen", len(self.replay_buffer)),
        ]
        return ret_val
