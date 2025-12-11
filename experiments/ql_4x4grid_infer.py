import argparse
import os
import sys
import re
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
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    pkl_file = sys.argv[1]
    assert pkl_file.endswith('.pkl')
    dst_dir=os.path.dirname(pkl_file)
    try:
        n_expand=int(re.search(r'expand(\d+)', dst_dir).group(1))
    except:
        print(f"using default n_expand=1")
        n_expand=1
    with open(pkl_file, "rb") as f:
        ql_agents = pickle.load(f)
    my_single_agent=len(ql_agents.keys())==1  #TODO

    env = SumoEnvironment(
        net_file="sumo_rl/nets/4x4-Lucas/4x4.net.xml",
        route_file="sumo_rl/nets/4x4-Lucas/4x4c1c2c1c2.rou.xml",
        use_gui=False,
        # use_gui=True,
        # num_seconds=80000,
        num_seconds=8000,
        min_green=5,
        delta_time=5,
        # single_agent=True
        my_single_agent=my_single_agent,
        n_expand=n_expand
    )
    initial_states = env.reset()

    for ts in ql_agents.keys():
        ql_agents[ts].state = env.encode(initial_states[ts], ts)


    done = {"__all__": False}
    pbar = tqdm(total=env.sim_max_time, position=0, desc=f"Run sim steps")
    pbar.update(env.begin_time-pbar.n)
    while not done["__all__"]:
        actions = {ts: ql_agents[ts].act(is_infer=True) for ts in ql_agents.keys()}
        # print(actions)
        # actions={'0': 1}
        s, r, done, info = env.step(action=actions)

        # 推理时需要更新 agent 的内部状态，否则一直用初始状态选择动作
        for agent_id in s.keys():
            ql_agents[agent_id].state = env.encode(s[agent_id], agent_id)
        system_total_waiting_time = info['system_total_waiting_time']
        pbar.update(env.sim_step-pbar.n)
        pbar.set_postfix({'total_waiting_time': f'{system_total_waiting_time:.2f}'})

    pbar.close()
    dst=f"{dst_dir}/infer_ql-4x4grid_run"
    env.save_csv(dst, 0)
    env.close()
    print(f"Saved to {dst}")
