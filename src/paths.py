"""
Where files live, and which device to train on.

The same code runs in two places:
  - on Kaggle  (data comes from /kaggle/input, outputs go to /kaggle/working)
  - on your Mac in VS Code (everything stays inside the project folder)
This file checks where it is running and picks the right folders.
"""
import os
from pathlib import Path

import torch

# True when the code runs inside a Kaggle notebook
ON_KAGGLE = os.path.exists("/kaggle/working")

# The project folder (the folder that contains src/)
PROJECT_DIR = Path(__file__).resolve().parents[1]

if ON_KAGGLE:
    RAW_FILE = Path("/kaggle/input/datasets/alincijov/"
                    "bilingual-sentence-pairs/fin.txt")
    WORK_DIR = Path("/kaggle/working")
else:
    RAW_FILE = PROJECT_DIR / "data" / "raw" / "fin.txt"
    WORK_DIR = PROJECT_DIR

DATA_DIR = WORK_DIR / "data" / "clean"        # cleaned splits
TOKENIZER_DIR = WORK_DIR / "data" / "tokenizers"
MODEL_DIR = WORK_DIR / "models"               # saved checkpoints
RESULTS_DIR = WORK_DIR / "results"            # charts and tables

for folder in [DATA_DIR, TOKENIZER_DIR, MODEL_DIR, RESULTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


def get_device():
    """NVIDIA GPU on Kaggle, Apple GPU on a Mac, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
