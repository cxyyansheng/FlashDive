"""Server for the three-point ablation, no extra requests to the graphics processor."""

import branch_worker as bw
from three_points import candidates

bw.predict = candidates
if __name__ == "__main__":
    bw.worker.serve()
