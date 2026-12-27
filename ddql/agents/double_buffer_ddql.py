import collections
import copy
import multiprocessing as mp
from collections.abc import Callable, Sequence
from logging import Logger, getLogger
from typing import Any

import numpy as np
import pfrl
import torch
from pfrl import agent
from pfrl.agents import dqn
from pfrl.explorer import Explorer
from pfrl.replay_buffer import batch_experiences
from pfrl.replay_buffers import PrioritizedReplayBuffer
from pfrl.utils.batch_states import batch_states
from pfrl.utils.contexts import evaluating

from ddql.agents.double_q_agent import DoubleQAgent
from ddql.double_q_funcs import MeanDiscreteActionValue, QNetwork
from ddql.double_replay_updater import DoubleReplayUpdater


class SimultaneousDoubleBufferDDQL(DoubleQAgent):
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

        self.replay_buffer1 = replay_buffer
        self.replay_buffer2 = copy.deepcopy(replay_buffer)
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
        self.replay_updater = DoubleReplayUpdater(
            replay_buffer_1=self.replay_buffer1,
            replay_buffer_2=self.replay_buffer2,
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
            self.replay_buffer1.capacity is not None
            and self.replay_buffer2.capacity is not None
            and (self.replay_buffer1.capacity + self.replay_buffer2.capacity)
            < self.replay_updater.replay_start_size
        ):
            raise ValueError("Replay start size cannot exceed replay buffer capacity.")

        self.log_stats = log_stats
        if self.log_stats:
            log_size = int(eval_interval / update_interval)
            self.action_disagreements = collections.deque(maxlen=log_size)
            self.tiebreak_disagreements = collections.deque(maxlen=eval_interval)

        self.rescale_gradients = rescale_gradients and type(self.model) == QNetwork
        if self.rescale_gradients:
            self.gradient_rescale_factor = 1 / float(self.model.num_heads)

    def update(
        self,
        experiences_1: list[list[dict[str, Any]]],
        experiences_2: list[list[dict[str, Any]]],
        errors_out: list | None = None,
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
        has_weight = "weight" in experiences_1[0][0]
        exp_batch_1 = batch_experiences(
            experiences_1,
            device=self.device,
            phi=self.phi,
            gamma=self.gamma,
            batch_states=self.batch_states,
        )
        exp_batch_2 = batch_experiences(
            experiences_2,
            device=self.device,
            phi=self.phi,
            gamma=self.gamma,
            batch_states=self.batch_states,
        )
        if has_weight:
            exp_batch_1["weights"] = torch.tensor(
                [elem[0]["weight"] for elem in experiences_1],
                device=self.device,
                dtype=torch.float32,
            )
            exp_batch_2["weights"] = torch.tensor(
                [elem[0]["weight"] for elem in experiences_2],
                device=self.device,
                dtype=torch.float32,
            )
            if errors_out is None:
                errors_out = []
        loss1, loss2 = self._compute_loss(
            exp_batch_1, exp_batch_2, errors_out=errors_out
        )
        if has_weight:
            assert isinstance(self.replay_buffer, PrioritizedReplayBuffer)
            self.replay_buffer.update_errors(errors_out)

        self.loss_record.append(
            float(loss1.detach().cpu().numpy()) + float(loss2.detach().cpu().numpy())
        )

        self.optimizer.zero_grad()
        loss1.backward(retain_graph=True)
        loss2.backward()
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
        action_selector_qout = self.target_model(
            batch_next_state, q_nums=int(not network_to_compute_target)
        )
        action_evaluator_qout = self.target_model(
            batch_next_state, q_nums=network_to_compute_target
        )
        actions_to_evaluate = action_selector_qout.greedy_actions
        target_q_max = action_evaluator_qout.evaluate_actions(actions_to_evaluate)

        if self.log_stats:
            target_greedy_actions = action_evaluator_qout.greedy_actions
            disagreements = len(target_greedy_actions) - torch.sum(
                target_greedy_actions == actions_to_evaluate
            )
            self.action_disagreements.append(
                disagreements.detach().cpu().numpy().ravel() / self.minibatch_size
            )
        batch_rewards = exp_batch["reward"]
        batch_terminal = exp_batch["is_state_terminal"]
        discount = exp_batch["discount"]

        return batch_rewards + discount * (1.0 - batch_terminal) * target_q_max

    def _compute_y_and_t(
        self,
        exp_batch_1: dict[str, Any],
        exp_batch_2: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:

        batch_size = exp_batch_1["reward"].shape[0]

        # Compute Q-values for current states
        batch_state_1 = exp_batch_1["state"]
        batch_state_2 = exp_batch_2["state"]

        qout_1 = self.model(batch_state_1, 0)
        qout_2 = self.model(batch_state_2, 1)

        batch_actions_1 = exp_batch_1["action"]
        batch_actions_2 = exp_batch_2["action"]
        batch_q1 = torch.reshape(
            qout_1.evaluate_actions(batch_actions_1), (batch_size, 1)
        )
        batch_q2 = torch.reshape(
            qout_2.evaluate_actions(batch_actions_2), (batch_size, 1)
        )

        with torch.no_grad():
            batch_q_target_1 = self._compute_target_values(exp_batch_1, 1)
            batch_q_target_2 = self._compute_target_values(exp_batch_2, 0)
            batch_q_target_1 = torch.reshape(batch_q_target_1, (batch_size, 1))
            batch_q_target_2 = torch.reshape(batch_q_target_2, (batch_size, 1))

        return batch_q1, batch_q2, batch_q_target_1, batch_q_target_2

    def _compute_loss(
        self,
        exp_batch_1: dict[str, Any],
        exp_batch_2: dict[str, Any],
        errors_out: list | None = None,
    ) -> torch.Tensor:
        """Compute the Q-learning loss for a batch of experiences


        Args:
          exp_batch (dict): A dict of batched arrays of transitions
        Returns:
          Computed loss from the minibatch of experiences
        """
        y1, y2, t1, t2 = self._compute_y_and_t(exp_batch_1, exp_batch_2)

        self.q_record.extend(
            (y1.detach().cpu().numpy().ravel() + y2.detach().cpu().numpy().ravel())
            / 2.0
        )

        if errors_out is not None:
            del errors_out[:]
            delta = torch.abs(y - t)
            if delta.ndim == 2:
                delta = torch.sum(delta, dim=1)
            delta = delta.detach().cpu().numpy()
            for e in delta:
                errors_out.append(e)

        if "weights" in exp_batch_1:
            return dqn.compute_weighted_value_loss(
                y,
                t,
                exp_batch_1["weights"],
                clip_delta=self.clip_delta,
                batch_accumulator=self.batch_accumulator,
            )
        else:
            loss1 = dqn.compute_value_loss(
                y1,
                t1,
                clip_delta=self.clip_delta,
                batch_accumulator=self.batch_accumulator,
            )
            loss2 = dqn.compute_value_loss(
                y2,
                t2,
                clip_delta=self.clip_delta,
                batch_accumulator=self.batch_accumulator,
            )
            return loss1, loss2

    def batch_act(self, batch_obs: Sequence[Any]) -> Sequence[Any]:
        with torch.no_grad(), evaluating(self.model):
            double_action_values = self._evaluate_model_and_update_recurrent_states(
                batch_obs, 2
            )
            batch_av = MeanDiscreteActionValue(
                [double_action_values.q1, double_action_values.q2]
            )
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

    def _batch_observe_train(
        self,
        batch_obs: Sequence[Any],
        batch_reward: Sequence[float],
        batch_done: Sequence[bool],
        batch_reset: Sequence[bool],
    ) -> None:

        for i in range(len(batch_obs)):
            self.t += 1
            self._cumulative_steps += 1
            # Update the target network
            if self.t % self.target_update_interval == 0:
                self.sync_target_network()
            if self.batch_last_obs[i] is not None:
                assert self.batch_last_action[i] is not None
                # Add a transition to the replay buffer
                transition = {
                    "state": self.batch_last_obs[i],
                    "action": self.batch_last_action[i],
                    "reward": batch_reward[i],
                    "next_state": batch_obs[i],
                    "next_action": None,
                    "is_state_terminal": batch_done[i],
                }
                replay_buffer = np.random.choice(
                    [self.replay_buffer1, self.replay_buffer2]
                )
                replay_buffer.append(env_id=i, **transition)
                if batch_reset[i] or batch_done[i]:
                    self.batch_last_obs[i] = None
                    self.batch_last_action[i] = None
                    self.replay_buffer1.stop_current_episode(env_id=i)
                    self.replay_buffer2.stop_current_episode(env_id=i)
            self.replay_updater.update_if_necessary(self.t)

    def _can_start_replay(self) -> bool:
        if len(self.replay_buffer1) + len(self.replay_buffer2) < self.replay_start_size:
            return False
        return True

    def _poll_pipe(
        self,
        actor_idx: int,
        pipe: mp.connection.Connection,
        replay_buffer_lock: mp.synchronize.Lock,
        exception_event: mp.synchronize.Event,
    ) -> None:
        if pipe.closed:
            return
        try:
            while pipe.poll() and not exception_event.is_set():
                cmd, data = pipe.recv()
                if cmd == "get_statistics":
                    assert data is None
                    with replay_buffer_lock:
                        stats = self.get_statistics()
                    pipe.send(stats)
                elif cmd == "load":
                    self.load(data)
                    pipe.send(None)
                elif cmd == "save":
                    self.save(data)
                    pipe.send(None)
                elif cmd == "transition":
                    with replay_buffer_lock:
                        if "env_id" not in data:
                            data["env_id"] = actor_idx
                        replay_buffer = np.random.choice(
                            [self.replay_buffer1, self.replay_buffer2]
                        )
                        replay_buffer.append(**data)
                        self._cumulative_steps += 1
                elif cmd == "stop_episode":
                    idx = actor_idx if data is None else data
                    with replay_buffer_lock:
                        self.replay_buffer1.stop_current_episode(env_id=idx)
                        self.replay_buffer2.stop_current_episode(env_id=idx)
                        stats = self.get_statistics()
                    pipe.send(stats)

                else:
                    raise RuntimeError(f"Unknown command from actor: {cmd}")
        except EOFError:
            pipe.close()
        except Exception:
            self.logger.exception("Poller loop failed. Exiting")
            exception_event.set()

    def _learner_loop(
        self,
        shared_model: torch.nn.Module,
        pipes: Sequence[mp.connection.Connection],
        replay_buffer_lock: mp.synchronize.Lock,
        stop_event: mp.synchronize.Event,
        exception_event: mp.synchronize.Event,
        n_updates: int | None = None,
        step_hooks: list[Callable[[None, agent.Agent, int], Any]] = [],
        optimizer_step_hooks: list[Callable[[None, agent.Agent, int], Any]] = [],
    ) -> None:
        try:
            update_counter = 0
            # To stop this loop, call stop_event.set()
            while not stop_event.is_set():
                # Update model if possible
                if not self._can_start_replay():
                    continue
                if n_updates is not None:
                    assert self.optim_t <= n_updates
                    if self.optim_t == n_updates:
                        stop_event.set()
                        break

                with replay_buffer_lock:
                    transitions_1 = self.replay_buffer1.sample(self.minibatch_size)
                    transitions_2 = self.replay_buffer2.sample(self.minibatch_size)
                self.update(transitions_1, transitions_2)

                # Update the shared model. This can be expensive if GPU is used
                # since this is a DtoH copy, so it is updated only at regular
                # intervals.
                update_counter += 1
                if update_counter % self.actor_update_interval == 0:
                    with self.update_counter.get_lock():
                        self.update_counter.value += 1
                        shared_model.load_state_dict(self.model.state_dict())

                # To keep the ratio of target updates to model updates,
                # here we calculate back the effective current timestep
                # from update_interval and number of updates so far.
                effective_timestep = self.optim_t * self.update_interval
                # We can safely assign self.t since in the learner
                # it isn't updated by any other method
                self.t = effective_timestep

                for hook in optimizer_step_hooks:
                    hook(None, self, self.optim_t)

                for hook in step_hooks:
                    hook(None, self, effective_timestep)

                if (
                    effective_timestep % self.target_update_interval == 0
                    and self.use_target_network
                ):
                    self.sync_target_network()
        except Exception:
            self.logger.exception("Learner loop failed. Exiting")
            exception_event.set()

    def get_statistics(self):
        stats = [
            ("average_q", dqn._mean_or_nan(self.q_record)),
            ("average_loss", dqn._mean_or_nan(self.loss_record)),
            ("cumulative_steps", self.cumulative_steps),
            ("n_updates", self.optim_t),
            ("rlen", len(self.replay_buffer1) + len(self.replay_buffer2)),
        ]
        return stats
