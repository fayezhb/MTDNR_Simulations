"""TL: vary number of source tasks K; both DGPs, target task is fixed."""
import os
import sys
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import Settings
from run_grid import main

VARIABLE = "K"
VALUES = (4, 6, 8, 12, 16, 20, 24)
DEFAULTS = Settings(k=20, d=50, n_source=600, n_target=100, repeats=20)
if __name__ == "__main__":
    main("TL", VARIABLE, VALUES, DEFAULTS)
