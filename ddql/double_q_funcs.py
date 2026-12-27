import pfrl
import torch
import torch.nn.functional as F
from pfrl import nn as pnn
from pfrl.initializers import init_chainer_default
from pfrl.q_functions import DiscreteActionValueHead
from torch import nn


def constant_bias_initializer(bias=0.0):
    @torch.no_grad()
    def init_bias(m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            m.bias.fill_(bias)

    return init_bias


class SingleSharedBias(nn.Module):
    """Single shared bias used in the Double DQN paper.

    You can add this link after a Linear layer with nobias=True to implement a
    Linear layer with a single shared bias parameter.

    See http://arxiv.org/abs/1509.06461.
    """

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros([1], dtype=torch.float32))

    def __call__(self, x):
        return x + self.bias.expand_as(x)


def construct_hidden_layers(env, obs_size, hidden_activation=nn.ReLU, **kwargs):
    if "NoFrameskip-v4" in env.spec.id or (
        "ALE/" in env.spec.id and "-v5" in env.spec.id
    ):
        return nn.Sequential(pnn.LargeAtariCNN(activation=hidden_activation))
    else:
        assert False, "Unsupported env.Spec"


def construct_output_layer(env, n_actions, single_shared_bias=False):
    if "NoFrameskip-v4" in env.spec.id or (
        "ALE/" in env.spec.id and "-v5" in env.spec.id
    ):
        if single_shared_bias:
            return nn.Sequential(
                init_chainer_default(nn.Linear(512, n_actions, bias=False)),
                SingleSharedBias(),
                DiscreteActionValueHead(),
            )
        else:
            return nn.Sequential(
                init_chainer_default(nn.Linear(512, n_actions)),
                DiscreteActionValueHead(),
            )
    else:
        assert False, "Unsupported"


def construct_network(
    env,
    obs_size,
    n_actions,
    n_heads,
    single_shared_bias=False,
    hidden_activation=nn.ReLU,
    **kwargs
):
    return QNetwork(
        construct_hidden_layers(env, obs_size, hidden_activation, **kwargs),
        [
            construct_output_layer(env, n_actions, single_shared_bias)
            for _ in range(n_heads)
        ],
        n_heads,
    )


def construct_q_func(
    env,
    obs_size,
    n_actions,
    double_network,
    num_heads,
    single_shared_bias=False,
    hidden_activation=nn.ReLU,
    **kwargs
):
    assert double_network == (num_heads is None)
    if double_network:
        return DoubleNetQFunc(
            construct_network(
                env,
                obs_size,
                n_actions,
                1,
                single_shared_bias=single_shared_bias,
                hidden_activation=hidden_activation,
                **kwargs
            ),
            construct_network(
                env,
                obs_size,
                n_actions,
                1,
                single_shared_bias=single_shared_bias,
                hidden_activation=hidden_activation,
                **kwargs
            ),
        )
    else:
        return construct_network(
            env,
            obs_size,
            n_actions,
            num_heads,
            single_shared_bias=single_shared_bias,
            hidden_activation=hidden_activation,
            **kwargs
        )


class DoubleDiscreteActionValue:
    """Q-function output for discrete action space.
    Args:
        q_values (torch.Tensor):
            Array of Q values whose shape is (batchsize, n_actions)
    """

    def __init__(self, discrete_action_value_1, discrete_action_value_2):
        self.q1 = discrete_action_value_1
        self.q2 = discrete_action_value_2


class MeanDiscreteActionValue(pfrl.action_value.DiscreteActionValue):
    """Q-function output for discrete action space.
    Args:
        q_values (torch.Tensor):
            Array of Q values whose shape is (batchsize, n_actions)
    """

    def __init__(self, davs):
        self.device = davs[0].device
        self.q1 = davs[0]
        self.q2 = davs[1]
        stacked_q_values = torch.stack([self.q1.q_values, self.q2.q_values])
        self.q_values = torch.mean(stacked_q_values, dim=0)
        self.n_actions = self.q_values.shape[1]
        self.q_values_formatter = davs[0].q_values_formatter


class DoubleNetQFunc(nn.Module):
    def __init__(self, q_func_1, q_func_2):
        super().__init__()
        self.q1 = q_func_1
        self.q2 = q_func_2

    def forward(self, x, q_nums=2):
        if q_nums == 0:
            return self.q1.forward(x)
        elif q_nums == 1:
            return self.q2.forward(x)
        else:
            assert q_nums == 2
            return DoubleDiscreteActionValue(self.q1.forward(x), self.q2.forward(x))


class QNetwork(nn.Module):
    def __init__(self, hidden_layers, heads, num_heads):
        super().__init__()
        self.hidden_layers = hidden_layers
        self.heads = torch.nn.ParameterList(heads)
        self.num_heads = num_heads
        assert len(heads) == num_heads

    def forward(self, x, q_nums=2):
        # Forward pass through the hidden layers
        hidden_output = self.hidden_layers(x)
        if self.num_heads == 1:
            return self.heads[0](hidden_output)
        else:
            if q_nums in [0, 1]:
                head = self.heads[q_nums]
                return head(hidden_output)
            else:
                assert q_nums == 2
                return DoubleDiscreteActionValue(
                    self.heads[0](hidden_output), self.heads[1](hidden_output)
                )


class AtariConvFeatures(nn.Module):
    """Shared convolutional trunk of the standard Atari (Nature 2015) network.

    This is the convolutional stack of ``pfrl.nn.LargeAtariCNN`` *without* its
    first fully connected layer, returning the flattened conv features (3136-d).
    Splitting the network here lets both fully connected (MLP) layers live in
    separate heads on top of a shared convolutional trunk.  Convolutions use the
    same initialization as ``LargeAtariCNN`` so the shared trunk is identical to
    the standard architecture.
    """

    def __init__(self, n_input_channels=4, activation=F.relu, bias=0.1):
        super().__init__()
        self.n_input_channels = n_input_channels
        self.activation = activation
        self.layers = nn.ModuleList(
            [
                nn.Conv2d(n_input_channels, 32, 8, stride=4),
                nn.Conv2d(32, 64, 4, stride=2),
                nn.Conv2d(64, 64, 3, stride=1),
            ]
        )
        self.apply(init_chainer_default)
        self.apply(constant_bias_initializer(bias=bias))

    def forward(self, state):
        h = state
        for layer in self.layers:
            h = self.activation(layer(h))
        return h.view(h.size(0), -1)


class SeparateMLPHead(nn.Module):
    def __init__(
        self,
        n_actions,
        n_input=3136,
        n_hidden=512,
        single_shared_bias=False,
        activation=F.relu,
        bias=0.1,
    ):
        super().__init__()
        self.activation = activation
        self.fc1 = nn.Linear(n_input, n_hidden)
        if single_shared_bias:
            self.output = nn.Linear(n_hidden, n_actions, bias=False)
            self.shared_bias = SingleSharedBias()
        else:
            self.output = nn.Linear(n_hidden, n_actions)
            self.shared_bias = None
        self.av_head = DiscreteActionValueHead()

        init_chainer_default(self.fc1)
        constant_bias_initializer(bias=bias)(self.fc1)
        init_chainer_default(self.output)

    def forward(self, conv_features):
        h = self.activation(self.fc1(conv_features))
        q = self.output(h)
        if self.shared_bias is not None:
            q = self.shared_bias(q)
        return self.av_head(q)


def construct_shared_conv_double_mlp_q_func(
    env,
    n_actions,
    num_heads=2,
    single_shared_bias=False,
    hidden_activation=F.relu,
    n_input_channels=4,
):
    env_id = env.spec.id
    assert "NoFrameskip-v4" in env_id or (
        "ALE/" in env_id and "-v5" in env_id
    ), "shared-conv / separate-MLP Q-function only supports the Atari architecture"
    conv_trunk = AtariConvFeatures(
        n_input_channels=n_input_channels, activation=hidden_activation
    )
    heads = [
        SeparateMLPHead(
            n_actions,
            single_shared_bias=single_shared_bias,
            activation=hidden_activation,
        )
        for _ in range(num_heads)
    ]
    return QNetwork(conv_trunk, heads, num_heads)
