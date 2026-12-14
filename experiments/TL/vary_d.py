"""TL: vary ambient dimension d; both DGPs, fixed target task per repeat."""
import os
import sys
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import Settings
from run_grid import main

VARIABLE = "d"
VALUES = (5, 10, 20, 50, 100, 120, 150)
DEFAULTS = Settings(k=20, d=50, n_source=600, n_target=100, repeats=20)
if __name__ == "__main__":
    main("TL", VARIABLE, VALUES, DEFAULTS)
