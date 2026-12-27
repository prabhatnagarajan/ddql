from ddql.agents import (
    DoubleDQN,
    DoubleNetDoubleDQN,
    SimultaneousDDQL,
    SimultaneousDoubleBufferDDQL,
    SimultaneousDoubleNetDoubleDQN,
)

agent_class_map = {
    "double_dqn": DoubleDQN,
    "double_dqn_tuned": DoubleDQN,
    "double_dqn_tuned_half_rr": DoubleDQN,
    "double_head_double_dqn": DoubleNetDoubleDQN,
    "double_head_double_dqn_init": DoubleNetDoubleDQN,
    "double_net_double_dqn": DoubleNetDoubleDQN,
    "double_net_double_buffer_ddql_tuned": SimultaneousDoubleBufferDDQL,
    "double_head_double_buffer_ddql_tuned": SimultaneousDoubleBufferDDQL,
    "double_head_ddql_tuned": SimultaneousDDQL,
    "mlp_ddql_tuned": SimultaneousDDQL,
    "double_head_ddql_tuned_double_rr": SimultaneousDDQL,
    "double_head_ddql_tuned_ablate_init": SimultaneousDDQL,
    "double_net_simul_ddql": SimultaneousDDQL,
    "double_net_ddql_tuned": SimultaneousDDQL,
    "double_net_ddql_tuned_double_rr": SimultaneousDDQL,
    "double_net_ddql_tuned_ablate_init": SimultaneousDDQL,
    "double_head_double_dqn_tuned": SimultaneousDoubleNetDoubleDQN,
    "double_net_double_dqn_tuned": SimultaneousDoubleNetDoubleDQN,
    "double_head_ddql_tuned_ablate_target": SimultaneousDDQL,
    "double_net_ddql_tuned_ablate_target": SimultaneousDDQL,
    "double_head_ddql_tuned_ablate_target_ablate_init": SimultaneousDDQL,
    "double_net_ddql_tuned_ablate_target_ablate_init": SimultaneousDDQL,
}


agent_choices = list(agent_class_map.keys())


def parse_agent(agent):
    assert agent in agent_choices
    return agent_class_map[agent]
