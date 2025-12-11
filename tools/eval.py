import argparse
import glob
from itertools import cycle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
import json



if __name__ == "__main__":
    prs = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter, description="""Plot Traffic Signal Metrics"""
    )
    prs.add_argument("file", help="Measures files\n")
    prs.add_argument("-l", nargs="+", default=None, help="File's legends\n")
    prs.add_argument("-t", type=str, default="", help="Plot title\n")
    prs.add_argument("-yaxis", type=str, default="system_total_waiting_time", help="The column to plot.\n")

    args = prs.parse_args()
    file=args.file
    assert file.endswith('.csv')
    df = pd.read_csv(file)

    suffix='infer' if 'infer' in file else 'train'
    dst=(Path(file).parent / f'new_eval_{suffix}.json').as_posix()
    with open(dst, 'w') as f:
        json.dump({
            f'{args.yaxis}_mean': df[args.yaxis].mean(),
            f'{args.yaxis}_std': df[args.yaxis].std(),
        }, f, indent=4)
    print(f"Saved eval to {dst}")
