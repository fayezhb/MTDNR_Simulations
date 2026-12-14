"""MTL: vary per-task training size n_k; both DGPs, same methods and metric."""
import os
import sys
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import Settings
from run_grid import main

VARIABLE = "n_k"
VALUES = (100, 200, 400, 600, 800, 1000, 1200)
DEFAULTS = Settings(k=20, d=50, n_source=600, repeats=20)
if __name__ == "__main__":
    main("MTL", VARIABLE, VALUES, DEFAULTS)
