"""One post-hoc snapshot using the original predictions and unmodified selections."""
import sys
import json
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "trial121"))
from experiment import Fits, orders, load_packets


@torch.no_grad()
def main():
    assert torch.cuda.device_count() == 1
    assert not (HERE/"complete.json").exists()
    assert not any((HERE / f).exists() for f in ("local_ids.json", "labels.json", "reference.json"))
    clock = time.monotonic()
    data = load_packets(ROOT / "trial120", "cuda")
    repeat = 0
    for c, tasks in enumerate(data):
        snapshots = []
        for j, order in enumerate(orders()):
            with np.load(ROOT/"trial121"/f"out{c}_{j:02d}.npz", allow_pickle=False) as f:
                assert order == f["order"].tolist()
                cols = f["masks"]
                which = f["pos"][:,1] == order[3]
                check = f["predictions"][1][:, which]
            state = Fits([tasks[t][0] for t in order[:4]], tasks[order[0]][1])
            w = state.all_columns(cols)
            matrix = torch.cat([(tasks[t][3] @ w).T >= .5 for t in order], dim=1).cpu().numpy()
            assert np.array_equal(matrix[:, which], check)
            repeat += check.size
            snapshots.append(matrix)
            print("verified", c, j, flush=True)
        np.savez_compressed(HERE/f"frozen{c}.npz", prediction=np.stack(snapshots))
    meta = dict(repeated=repeat, seconds=time.monotonic()-clock,
                peak=torch.cuda.max_memory_allocated(), device=torch.cuda.get_device_name())
    (HERE/"complete.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    main()
