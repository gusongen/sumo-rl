from pathlib import Path
import shutil
root=Path("/home/bj-01/sumo-rl/outputs/4x4")

for dir in root.iterdir():
    if not dir.is_dir():
        continue
    has_pkl=False
    has_csv=False
    for file in dir.iterdir():
        if not file.is_file():
            continue
        if str(file).endswith(".pkl"):
            has_pkl=True
        if str(file).endswith(".csv"):
            has_csv=True
    if not (has_pkl or has_csv):
        shutil.rmtree(dir)