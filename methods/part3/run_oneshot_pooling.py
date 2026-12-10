"""Score local patch neighborhoods for the training-side fusion validation."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shared_protocol.metrics import normal_threshold
from shared_protocol.protocol import CATEGORIES, SEEDS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def local_scores(grid):
    grid = grid.astype(np.float32)
    ranked = np.sort(grid.ravel())
    count = max(1, int(ranked.size * 0.01))
    pair = max((grid[1:] + grid[:-1]).max(), (grid[:, 1:] + grid[:, :-1]).max()) / 2
    diagonal = max((grid[1:, 1:] + grid[:-1, :-1]).max(),
                   (grid[1:, :-1] + grid[:-1, 1:]).max()) / 2
    return ranked[-count:].mean(), ranked[-3:].mean(), pair, max(pair, diagonal)
