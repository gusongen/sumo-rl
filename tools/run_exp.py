import os

dirs=[
    "/home/bj-01/sumo-rl/outputs/4x4/20251210_154938_8000_decentralized_control_expand1_random",
    "/home/bj-01/sumo-rl/outputs/4x4/20251210_234808_8000_centralized_control_expand1_discretized_2",
    "/home/bj-01/sumo-rl/outputs/4x4/20251210_231220_8000_decentralized_control_expand3_discretized_d2_q6_avg2lane",
    "/home/bj-01/sumo-rl/outputs/4x4/20251210_231221_8000_decentralized_control_expand4_discretized_d2_q6_avg2lane",
    "/home/bj-01/sumo-rl/outputs/4x4/20251210_224715_8000_decentralized_control_expand2_discretized_d2_q6_avg2lane",
    "/home/bj-01/sumo-rl/outputs/4x4/20251210_223422_8000_decentralized_control_expand1_discretized_d2_q6_avg2lane",
]

for dir in dirs:
    for file in [
       "ql-4x4grid_run1_conn0_ep4.csv",
       "infer_ql-4x4grid_run_conn0_ep0.csv"
    ]:
        src=os.path.join(dir,file)
        if not os.path.exists(src):
            continue
        # vis
        cmd=f'python tools/plot.py -f {src}'
        os.system(cmd)

        # eval
        cmd=f'python tools/eval.py {src}'
        os.system(cmd)
        # break
    # break