"""Re-draw the figures from an existing results folder without re-training.

Usage:  python src/regen_figures.py results/
It loads the CSV tables written by the notebook and executes the notebook's figure cell
(section 13 of src/langid_wili.py), so the figures always match the notebook code.
"""
import json, re, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path(sys.argv[1]).resolve()
T = OUT_DIR / "tables"
conf = json.load(open(OUT_DIR / "config.json"))
CFG, RUNS = conf["CFG"], {k: tuple(v) for k, v in conf["RUNS"].items()}

hist_df = pd.read_csv(T / "training_history.csv")
short_df = pd.read_csv(T / "accuracy_vs_length.csv")
bench_df = pd.read_csv(T / "size_speed_quantization.csv")
runs = pd.read_csv(T / "runs.csv")
best_run = runs.loc[runs.best_val_acc.idxmax(), "run"]
per_lang = pd.read_csv(T / f"per_language_f1_{best_run}.csv")
DISPLAY = {"tiny_aug": "Transformer-tiny", "small_aug": "Transformer-small", "base_aug": "Transformer-base",
           "small_noaug": "Transformer-small (no crop aug.)", "fasttext_bin": "FastText (.bin)",
           "fasttext_ftz": "FastText (.ftz, quantized)"}

src = (Path(__file__).parent / "langid_wili.py").read_text(encoding="utf-8")
cell = re.search(r"# ## 13\. Figures\n\n# %%\n(.*?)\n# %% \[markdown\]", src, re.S).group(1)
plt.show = lambda *a, **k: None
exec(cell, dict(globals()))
print("figures written to", OUT_DIR / "figures")
