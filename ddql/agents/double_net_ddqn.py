import collections
from collections.abc import Callable, Sequence
from logging import Logger, getLogger
from typing import Any

import numpy as np
import pfrl
import torch
from pfrl.agents import dqn
from pfrl.explorer import Explorer
from pfrl.replay_buffer import (
    ReplayUpdater,
    batch_experiences,
)
from pfrl.replay_buffers import PrioritizedReplayBuffer
from pfrl.utils.batch_states import batch_states
from pfrl.utils.contexts import evaluating

from ddql.agents.double_q_agent import DoubleQAgent
from ddql.double_q_funcs import MeanDiscreteActionValue, QNetwork


class DoubleNetDoubleDQN(DoubleQAgent):
    """Deep Q-Network algorithm.

    Args:
        q_function (StateQFunction): Q-function
        optimizer (Optimizer): Optimizer that is already setup
        replay_buffer (ReplayBuffer): Replay buffer
        gamma (float): Discount factor
        explorer (Explorer): Explorer that specifies an exploration strategy.
        gpu (int): GPU device id if not None nor negative.
        replay_start_size (int): if the replay buffer's size is less than
            replay_start_size, skip update
        minibatch_size (int): Minibatch size
        update_interval (int): Model update interval in step
        target_update_interval (int): Target model update interval in step
        clip_delta (bool): Clip delta if set True
        phi (callable): Feature extractor applied to observations
        target_update_method (str): 'hard' or 'soft'.
        soft_update_tau (float): Tau of soft target update.
        n_times_update (int): Number of repetition of update
        batch_accumulator (str): 'mean' or 'sum'
        episodic_update_len (int or None): Subsequences of this length are used
            for update if set int and episodic_update=True
        logger (Logger): Logger used
        batch_states (callable): method which makes a batch of observations.
            default is `pfrl.utils.batch_states.batch_states`
        recurrent (bool): If set to True, `model` is assumed to implement
            `pfrl.nn.Recurrent` and is updated in a recurrent
            manner.
        max_grad_norm (float or None): Maximum L2 norm of the gradient used for
            gradient clipping. If set to None, the gradient is not clipped.
        rescale_gradients (bool): Whether or not gradients should be rescaled for Double Head.
    """

    def __init__(
        self,
        q_function: torch.nn.Module,
        optimizer: torch.optim.Optimizer,  # type: ignore  # somehow mypy complains
        replay_buffer: pfrl.replay_buffer.AbstractReplayBuffer,
        gamma: float,
        explorer: Explorer,
        use_target_network: bool = True,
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
        log_stats=False,
        rescale_gradients=True,
        eval_interval=250_000,
    ):
        self.model = q_function

        if gpu is not None and gpu >= 0:
            assert torch.cuda.is_available()
            self.device = torch.device(f"cuda:{gpu}")
            self.model.to(self.device)
        else:
            self.device = torch.device("cpu")

        self.replay_buffer = replay_buffer
        self.optimizer = optimizer
        self.gamma = gamma
        self.explorer = explorer
        self.use_target_network = use_target_network
        self.gpu = gpu
        self.target_update_interval = target_update_interval
        self.clip_delta = clip_delta
        self.phi = phi
        self.target_update_method = target_update_method
        self.soft_update_tau = soft_update_tau
        self.batch_accumulator = batch_accumulator
        assert batch_accumulator in ("mean", "sum")
        self.logger = logger
        self.batch_states = batch_states
        update_func: Callable[..., None]
        update_func = self.update
        self.replay_updater = ReplayUpdater(
            replay_buffer=replay_buffer,
            update_func=update_func,
            batchsize=minibatch_size,
            episodic_update=recurrent,
            episodic_update_len=episodic_update_len,
            n_times_update=n_times_update,
            replay_start_size=replay_start_size,
            update_interval=update_interval,
        )
        self.minibatch_size = minibatch_size
        self.episodic_update_len = episodic_update_len
        self.replay_start_size = replay_start_size
        self.update_interval = update_interval
        self.eval_interval = eval_interval
        self.max_grad_norm = max_grad_norm

        assert (
            target_update_interval % update_interval == 0
        ), "target_update_interval should be a multiple of update_interval"

        self.t = 0
        self.optim_t = 0  # Compensate pytorch optim not having `t`
        self._cumulative_steps = 0
        self.target_model = dqn.make_target_model_as_copy(self.model)

        # Statistics
        self.q_record: collections.deque = collections.deque(maxlen=1000)
        self.loss_record: collections.deque = collections.deque(maxlen=100)

        # Recurrent states of the model
        self.train_recurrent_states: Any = None
        self.train_prev_recurrent_states: Any = None
        self.test_recurrent_states: Any = None

        # Error checking
        if (
            self.replay_buffer.capacity is not None
            and self.replay_buffer.capacity < self.replay_updater.replay_start_size
        ):
            raise ValueError("Replay start size cannot exceed replay buffer capacity.")

        self.log_stats = log_stats
        if self.log_stats:
            log_size = int(eval_interval / update_interval)
            self.action_disagreements = collections.deque(maxlen=log_size)
            self.q_diffs = collections.deque(maxlen=log_size)
            self.tiebreak_disagreements = collections.deque(maxlen=eval_interval)

        self.rescale_gradients = rescale_gradients and type(self.model) == QNetwork
        if self.rescale_gradients:
            self.gradient_rescale_factor = 1 / float(self.model.num_heads)
        self.acting_network = 2

    def update(
        self, experiences: list[list[dict[str, Any]]], errors_out: list | None = None
    ) -> None:
        """Update the model from experiences

        Args:
            experiences (list): List of lists of dicts.
                For DQN, each dict must contains:
                  - state (object): State
                  - action (object): Action
                  - reward (float): Reward
                  - is_state_terminal (bool): True iff next state is terminal
                  - next_state (object): Next state
                  - weight (float, optional): Weight coefficient. It can be
                    used for importance sampling.
            errors_out (list or None): If set to a list, then TD-errors
                computed from the given experiences are appended to the list.

        Returns:
            None
        """
        has_weight = "weight" in experiences[0][0]
        exp_batch = batch_experiences(
            experiences,
            device=self.device,
            phi=self.phi,
            gamma=self.gamma,
            batch_states=self.batch_states,
        )
        if has_weight:
            exp_batch["weights"] = torch.tensor(
                [elem[0]["weight"] for elem in experiences],
                device=self.device,
                dtype=torch.float32,
            )
            if errors_out is None:
                errors_out = []
        loss = self._compute_loss(exp_batch, errors_out=errors_out)
        if has_weight:
            assert isinstance(self.replay_buffer, PrioritizedReplayBuffer)
            self.replay_buffer.update_errors(errors_out)

        self.loss_record.append(float(loss.detach().cpu().numpy()))

        self.optimizer.zero_grad()
        loss.backward()
        if self.max_grad_norm is not None:
            pfrl.utils.clip_l2_grad_norm_(self.model.parameters(), self.max_grad_norm)
        if self.rescale_gradients:
            for name, param in self.model.named_parameters():
                if "hidden_layers" in name:
                    param.grad *= self.gradient_rescale_factor
        self.optimizer.step()
        self.optim_t += 1

    def _compute_target_values(
        self, exp_batch: dict[str, Any], network_to_compute_target
    ) -> torch.Tensor:
        batch_next_state = exp_batch["next_state"]

        next_qout = self.model(
            batch_next_state, q_nums=int(not network_to_compute_target)
        )
        actions_to_evaluate = next_qout.greedy_actions
        model_to_compute_target = (
            self.target_model if self.use_target_network else self.model
        )
        target_next_qout = model_to_compute_target(
            batch_next_state, q_nums=network_to_compute_target
        )
        next_q_max = target_next_qout.evaluate_actions(actions_to_evaluate)

        if self.log_stats:
            other_q_greedy_actions = target_next_qout.greedy_actions
            disagreements = len(other_q_greedy_actions) - torch.sum(
                other_q_greedy_actions == actions_to_evaluate
            )
            self.action_disagreements.append(
                disagreements.detach().cpu().numpy().ravel() / self.minibatch_size
            )

            dqn_tgt_next_qout = model_to_compute_target(
                batch_next_state, q_nums=int(not network_to_compute_target)
            )
            dqn_q_max = dqn_tgt_next_qout.evaluate_actions(
                dqn_tgt_next_qout.greedy_actions
            )
            q_diff = dqn_q_max - next_q_max
            self.q_diffs.append(q_diff.mean().detach().cpu().numpy().ravel())

        batch_rewards = exp_batch["reward"]
        batch_terminal = exp_batch["is_state_terminal"]
        discount = exp_batch["discount"]

        return batch_rewards + discount * (1.0 - batch_terminal) * next_q_max

    def _compute_y_and_t(
        self, exp_batch: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor]:

        network_to_update = np.random.choice(2)
        batch_size = exp_batch["reward"].shape[0]

        # Compute Q-values for current states
        batch_state = exp_batch["state"]

        qout = self.model(batch_state, network_to_update)

        batch_actions = exp_batch["action"]
        batch_q = torch.reshape(qout.evaluate_actions(batch_actions), (batch_size, 1))

        with torch.no_grad():
            batch_q_target = torch.reshape(
                self._compute_target_values(exp_batch, int(not network_to_update)),
                (batch_size, 1),
            )

        return batch_q, batch_q_target

    def _compute_loss(
        self, exp_batch: dict[str, Any], errors_out: list | None = None
    ) -> torch.Tensor:
        """Compute the Q-learning loss for a batch of experiences


        Args:
          exp_batch (dict): A dict of batched arrays of transitions
        Returns:
          Computed loss from the minibatch of experiences
        """
        y, t = self._compute_y_and_t(exp_batch)

        self.q_record.extend(y.detach().cpu().numpy().ravel())

        if errors_out is not None:
            del errors_out[:]
            delta = torch.abs(y - t)
            if delta.ndim == 2:
                delta = torch.sum(delta, dim=1)
            delta = delta.detach().cpu().numpy()
            for e in delta:
                errors_out.append(e)

        if "weights" in exp_batch:
            return dqn.compute_weighted_value_loss(
                y,
                t,
                exp_batch["weights"],
                clip_delta=self.clip_delta,
                batch_accumulator=self.batch_accumulator,
            )
        else:
            return dqn.compute_value_loss(
                y,
                t,
                clip_delta=self.clip_delta,
                batch_accumulator=self.batch_accumulator,
            )

    def compute_q(
        self, batch_obs: Sequence[Any], batch_action: Sequence[Any]
    ) -> Sequence[Any]:
        with torch.no_grad(), evaluating(self.model):
            if self.acting_network == 2:
                double_action_values = self._evaluate_model_and_update_recurrent_states(
                    batch_obs, 2
                )
                batch_av = MeanDiscreteActionValue(
                    [double_action_values.q1, double_action_values.q2]
                )
            else:
                batch_av = self._evaluate_model_and_update_recurrent_states(
                    batch_obs, self.acting_network
                )
            q_values = batch_av.q_values
            batch_q_values = q_values[torch.arange(q_values.shape[0]), batch_action]
            return batch_q_values

    def batch_act(self, batch_obs: Sequence[Any]) -> Sequence[Any]:
        with torch.no_grad(), evaluating(self.model):
            if self.acting_network == 2:
                double_action_values = self._evaluate_model_and_update_recurrent_states(
                    batch_obs, 2
                )
                batch_av = MeanDiscreteActionValue(
                    [double_action_values.q1, double_action_values.q2]
                )
            if self.log_stats:
                q1_greedy = batch_av.q1.greedy_actions.detach().cpu().numpy()
                q2_greedy = batch_av.q2.greedy_actions.detach().cpu().numpy()
                mean_greedy = batch_av.q2.greedy_actions.detach().cpu().numpy()
                disagreement = np.sum(
                    mean_greedy != q1_greedy and mean_greedy != q2_greedy
                )
                self.tiebreak_disagreements.append(disagreement)
            if self.acting_network == 0:
                batch_av = batch_av.q1
            elif self.acting_network == 1:
                batch_av = batch_av.q2
            batch_argmax = batch_av.greedy_actions.detach().cpu().numpy()
        if self.training:
            batch_action = [
                self.explorer.select_action(
                    self.t,
                    lambda: batch_argmax[i],
                    action_value=batch_av[i : i + 1],
                )
                for i in range(len(batch_obs))
            ]
            self.batch_last_obs = list(batch_obs)
            self.batch_last_action = list(batch_action)
        else:
            batch_action = batch_argmax
        return batch_action

    def get_statistics(self):
        stats = [
            ("average_q", dqn._mean_or_nan(self.q_record)),
            ("average_loss", dqn._mean_or_nan(self.loss_record)),
            ("cumulative_steps", self.cumulative_steps),
            ("n_updates", self.optim_t),
            ("rlen", len(self.replay_buffer)),
        ]
        if self.log_stats:
            stats.append(
                ("disagreement_percentage", dqn._mean_or_nan(self.action_disagreements))
            )
            stats.append(("double_minus_dqn_q", dqn._mean_or_nan(self.q_diffs)))
            stats.append(
                (
                    "tiebreak_disagreements",
                    dqn._mean_or_nan(self.tiebreak_disagreements),
                )
            )
        return stats
