import argparse
import os
import sys

import pandas as pd
from tqdm import tqdm

import time
if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")

from sumo_rl import SumoEnvironment
from sumo_rl.agents import QLAgent,QLAgentMultiBinary
from sumo_rl.exploration import EpsilonGreedy,EpsilonGreedyMultiBinary
import pickle

if __name__ == "__main__":
    alpha = 0.1
    gamma = 0.99
    decay = 1
    runs = 1
    episodes = 4
    num_seconds=8000
    my_single_agent=False
    n_expand=int(sys.argv[1]) if len(sys.argv) > 1 else 1
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if my_single_agent:
        exp_name='centralized_control'
    else:
        exp_name='decentralized_control'
    # dst_dir=f"outputs/4x4/{timestamp}_{num_seconds}_{exp_name}_expand{n_expand}"
    # dst_dir=f"outputs/4x4/{timestamp}_{num_seconds}_{exp_name}_expand{n_expand}_random"
    # dst_dir=f"outputs/4x4/{timestamp}_{num_seconds}_{exp_name}_expand{n_expand}_discretized_2"
    dst_dir=f"outputs/4x4/{timestamp}_{num_seconds}_{exp_name}_expand{n_expand}_discretized_d2_q6_avg2lane"
    os.makedirs(dst_dir, exist_ok=True)
    env = SumoEnvironment(
        net_file="sumo_rl/nets/4x4-Lucas/4x4.net.xml",
        route_file="sumo_rl/nets/4x4-Lucas/4x4c1c2c1c2.rou.xml",
        # use_gui=True,
        num_seconds=num_seconds,
        # num_seconds=8000,
        min_green=5,
        delta_time=5,
        # single_agent=True
        my_single_agent=my_single_agent,
        n_expand=n_expand
    )
    for run in range(1, runs + 1):
        initial_states = env.reset()
        if my_single_agent:
            ts = '0'
            ql_agents = {
                ts: QLAgentMultiBinary(
                    starting_state=env.encode(initial_states[ts], ts),
                    state_space=env.observation_space,
                    action_space=env.action_space,
                    alpha=alpha,
                    gamma=gamma,
                    exploration_strategy=EpsilonGreedyMultiBinary(initial_epsilon=0.05, min_epsilon=0.005, decay=decay),
                )
            }
        else:
            ql_agents = {
                ts: QLAgent(
                    starting_state=env.encode(initial_states[ts], ts),
                    state_space=env.observation_space,
                    action_space=env.action_space,
                    alpha=alpha,
                    gamma=gamma,
                    exploration_strategy=EpsilonGreedy(initial_epsilon=0.05, min_epsilon=0.005, decay=decay),
                )
                for ts in env.ts_ids
            }

        for episode in tqdm(range(1, episodes + 1), position=0, desc=f"Run episodes"):
            if episode != 1:
                initial_states = env.reset()
                for ts in initial_states.keys():
                    ql_agents[ts].state = env.encode(initial_states[ts], ts)

            infos = []
            done = {"__all__": False}
            pbar = tqdm(total=env.sim_max_time, position=1, desc=f"Run sim steps")
            pbar.update(env.begin_time-pbar.n)
            while not done["__all__"]:
                actions = {ts: ql_agents[ts].act() for ts in ql_agents.keys()}
                # print(actions)
                # actions={'0': 1}
                s, r, done, info = env.step(action=actions)

                system_total_waiting_time = info['system_total_waiting_time']

                for agent_id in s.keys():
                    ql_agents[agent_id].learn(next_state=env.encode(s[agent_id], agent_id), reward=r[agent_id])
                # print([len(agent.q_table) for agent in ql_agents.values()])
                pbar.update(env.sim_step-pbar.n)
                pbar.set_postfix({'total_waiting_time': f'{system_total_waiting_time:.2f}'})
            pbar.close()

            env.save_csv(f"{dst_dir}/ql-4x4grid_run{run}", episode)
            with open(f"{dst_dir}/ql_agents_{run}_{episode}.pkl", "wb") as f:
                pickle.dump(ql_agents, f)

    env.close()
    print(f"Saved to {dst_dir}")
