# %% [markdown]
# # Language Identification on WiLI-2018 with a Lightweight Character-Level Transformer
#
# **Course project** – Deep Learning, project 5.6 (Language Identification)
#
# This notebook is the complete, self-contained experimental software for the project.
# It downloads the WiLI-2018 dataset, trains a family of small character-level Transformer
# encoders and a FastText baseline, and produces every table and figure used in the report:
#
# 1. **Main comparison** – accuracy / macro-F1 on the full WiLI-2018 test set (235 languages).
# 2. **Extension 1 – speed and size** – Transformer vs. FastText: parameters, file size on disk,
#    CPU latency (1 thread) and throughput.
# 3. **Extension 2 – short inputs** – accuracy as a function of input length
#    (1…50 words and 5…200 characters), evaluated on identical strings for every model.
# 4. **Extension 3 – quantization for the browser** – ONNX export, int8 dynamic quantization
#    with ONNX Runtime, accuracy/size/latency of the int8 model, and the files for a static web
#    demo (`web/`) that runs the model with `onnxruntime-web`.
#
# ## How to reproduce
# **On Kaggle** (used for the reported results; the run continues with the browser closed):
# 1. In the right-hand panel set *Session options → Accelerator: GPU T4* and *Internet: On*
#    (Internet requires a phone-verified account).
# 2. **Save Version → Save & Run All (Commit)**.
# 3. When the version finishes, `results.zip` is in the notebook's **Output** tab.
#
# **On Google Colab:** select **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.
# `results.zip` is downloaded at the end. Keep the tab open during the run.
#
# On a Tesla T4, training the four Transformers took about 116 minutes in total and FastText under
# 5 minutes; evaluation, export and CPU benchmarks come on top of that.
#
# All hyper-parameters and seeds are in the **Configuration** cell. Setting `QUICK = True`
# runs the whole pipeline on a tiny subset in a few minutes (smoke test only – not for reporting).

# %% [markdown]
# ## 0. Environment setup

# %%
import os, sys, subprocess, importlib.util

# Kaggle images also ship the `google.colab` module, so Kaggle is detected first.
IN_KAGGLE = os.path.exists("/kaggle/working") or "KAGGLE_KERNEL_RUN_TYPE" in os.environ
IN_COLAB = (not IN_KAGGLE) and ("google.colab" in sys.modules or os.path.exists("/content"))
ON_CLOUD = IN_COLAB or IN_KAGGLE

# Extra packages (PyTorch, NumPy, pandas, matplotlib, scikit-learn come preinstalled on Colab).
# Versions are pinned so the run is reproducible.
PIP_PACKAGES = ["onnx==1.23.2", "onnxruntime==1.32.0", "onnxscript==0.7.2"]

def pip(*args):
    return subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args]).returncode

def ensure_fasttext():
    """Official fastText. `fasttext-wheel` ships prebuilt binaries of the official 0.9.2 release
    (Python <= 3.12); otherwise build the official 0.9.3 source with a compatible pybind11 (< 3)."""
    if importlib.util.find_spec("fasttext") is not None:
        return
    if pip("fasttext-wheel==0.9.2") != 0:
        pip("pybind11<3", "setuptools", "wheel")
        if pip("--no-build-isolation", "fasttext==0.9.3") != 0:
            raise RuntimeError("Could not install fastText")

if ON_CLOUD:
    import socket
    try:
        socket.create_connection(("pypi.org", 443), timeout=10).close()
    except OSError:
        raise RuntimeError(
            "No internet access. On Kaggle open the right-hand panel > Session options > Internet: On "
            "(requires a phone-verified account), then run again.") from None
    if pip(*PIP_PACKAGES) != 0:
        raise RuntimeError("pip install failed - see the messages above")
ensure_fasttext()

# %%
import json, time, math, random, shutil, zipfile, platform, unicodedata, urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
if not ON_CLOUD:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score
import fasttext
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Python", platform.python_version(), "| torch", torch.__version__, "| device", DEVICE,
      "| onnxruntime", ort.__version__, "| numpy", np.__version__)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# %% [markdown]
# ## 1. Configuration
# Every value that influences the results is defined here and saved to `results/config.json`.

# %%
QUICK = False          # True = smoke test on a tiny subset (minutes); False = full experiment
if os.environ.get("LANGID_QUICK") == "1":
    QUICK = True

# Colab only: keep checkpoints, models and results on Google Drive so that a disconnect does not lose
# progress. Re-running the notebook ("Run all") skips finished runs and resumes an interrupted run from
# its last completed epoch. Colab asks for permission to access Drive when this cell runs.
USE_DRIVE = False        # set True to save on Google Drive (Colab only)

if IN_KAGGLE:
    ROOT = Path("/kaggle/temp")        # scratch space; not kept after the session
elif IN_COLAB:
    ROOT = Path("/content")
else:
    ROOT = Path(os.environ.get("LANGID_ROOT", ".")).resolve()
if IN_KAGGLE:
    # Everything under /kaggle/working is kept as the notebook's Output when it is run with
    # "Save Version > Save & Run All (Commit)" - that run continues with the browser closed.
    WORK = Path("/kaggle/working")
elif IN_COLAB and USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK = Path("/content/drive/MyDrive") / ("langid_wili_quick" if QUICK else "langid_wili")
else:
    WORK = ROOT
DATA_DIR = ROOT / "data"        # local disk (re-downloaded in ~1 minute)
TMP_DIR = ROOT / "tmp"          # local scratch files
OUT_DIR = WORK / "results"
MODEL_DIR = WORK / "models"
WEB_DIR = OUT_DIR / "web"
for d in (DATA_DIR, TMP_DIR, OUT_DIR, MODEL_DIR, WEB_DIR, OUT_DIR / "figures", OUT_DIR / "tables"):
    d.mkdir(parents=True, exist_ok=True)
print("models and results are saved in:", WORK)

CFG = dict(
    seed=42,
    dataset_url="https://zenodo.org/records/841984/files/wili-2018.zip?download=1",
    # --- data / tokenisation ---
    unicode_normalization="NFC",
    min_char_freq=3,          # characters seen < 3 times in training -> <unk>
    max_len=256,              # max characters fed to the Transformer (training & inference)
    val_frac=0.10,            # stratified validation split carved out of the official train split
    # --- training (shared by all Transformer runs) ---
    batch_size=128,
    epochs=15,
    weight_decay=0.01,
    warmup_frac=0.05,
    label_smoothing=0.1,
    dropout=0.1,
    grad_clip=1.0,
    amp=True,                 # mixed precision on GPU
    # --- length augmentation (random-length crops during training) ---
    crop_prob=0.5,            # probability that a training sample is a short random crop
    min_crop=5,               # minimum crop length in characters
    # --- evaluation ---
    word_lengths=[1, 2, 3, 5, 10, 20, 50],
    char_lengths=[5, 10, 20, 50, 100, 200],
    short_max_per_lang=40,    # paragraphs per language in the short-text sets
    test_sub_per_lang=20,     # stratified test subset used for ONNX / quantized models
    bench_n=300,              # samples for latency benchmarks
    bench_repeats=3,
    bench_threads=1,
    onnx_opset=17,
    ship_run="small_aug",     # the model exported for the browser demo
)

# Transformer sizes. lr = peak learning rate of the warm-up + cosine schedule.
MODEL_SIZES = {
    "tiny":  dict(d_model=64,  n_layers=2, n_heads=2, d_ff=256,  lr=1e-3),
    "small": dict(d_model=128, n_layers=4, n_heads=4, d_ff=512,  lr=1e-3),
    "base":  dict(d_model=256, n_layers=6, n_heads=8, d_ff=1024, lr=5e-4),
}
# Runs: name -> (size, use length augmentation). "small_noaug" is the ablation.
RUNS = {
    "tiny_aug":    ("tiny", True),
    "small_aug":   ("small", True),
    "base_aug":    ("base", True),
    "small_noaug": ("small", False),
}
# FastText supervised baseline (character n-grams 1–4, trained on the same split).
FT_CFG = dict(dim=16, minn=1, maxn=4, wordNgrams=1, minCount=3, bucket=1_000_000,
              epoch=25, lr=0.5, loss="softmax", seed=42)
FT_QUANT_CFG = dict(cutoff=100_000, retrain=True, qnorm=True, dsub=2)

if QUICK:
    CFG.update(epochs=2, short_max_per_lang=4, test_sub_per_lang=2, bench_n=30, bench_repeats=1)
    CFG["quick_train_per_lang"], CFG["quick_test_per_lang"] = 40, 10
    CFG["quick_max_steps"] = 8
    FT_CFG.update(epoch=2, bucket=50_000)
    FT_QUANT_CFG.update(cutoff=5_000)

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(CFG["seed"])

json.dump(dict(CFG=CFG, MODEL_SIZES=MODEL_SIZES, RUNS=RUNS, FT_CFG=FT_CFG, FT_QUANT_CFG=FT_QUANT_CFG,
               QUICK=QUICK), open(OUT_DIR / "config.json", "w"), indent=2)
print("QUICK mode:", QUICK)

# %% [markdown]
# ## 2. Dataset: WiLI-2018
# WiLI-2018 (Thoma, 2018) contains 235,000 Wikipedia paragraphs in 235 languages, with an official
# balanced split of 500 training and 500 test paragraphs per language. We carve a stratified 10 %
# validation set out of the training split; the official test split is used only for final numbers.

# %%
zip_path = DATA_DIR / "wili-2018.zip"
if not (DATA_DIR / "x_train.txt").exists():
    print("Downloading WiLI-2018 ...")
    urllib.request.urlretrieve(CFG["dataset_url"], zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_DIR)

def read_lines(p):
    with open(p, encoding="utf-8") as f:
        return f.read().split("\n")[:-1]   # files end with a trailing newline

def norm(s):
    return unicodedata.normalize(CFG["unicode_normalization"], s)

x_train_all = [norm(s) for s in read_lines(DATA_DIR / "x_train.txt")]
y_train_all = read_lines(DATA_DIR / "y_train.txt")
x_test = [norm(s) for s in read_lines(DATA_DIR / "x_test.txt")]
y_test = read_lines(DATA_DIR / "y_test.txt")
labels_df = pd.read_csv(DATA_DIR / "labels.csv", sep=";")
LABELS = sorted(set(y_train_all))
LAB2ID = {l: i for i, l in enumerate(LABELS)}
NAME = dict(zip(labels_df["Label"], labels_df["English"]))
print(f"train {len(x_train_all):,} | test {len(x_test):,} | languages {len(LABELS)}")

def stratified_take(xs, ys, per_lang, seed):
    rng = np.random.RandomState(seed)
    by = defaultdict(list)
    for i, y in enumerate(ys):
        by[y].append(i)
    idx = []
    for y in sorted(by):
        idx += list(rng.choice(by[y], size=min(per_lang, len(by[y])), replace=False))
    idx.sort()
    return [xs[i] for i in idx], [ys[i] for i in idx]

if QUICK:
    x_train_all, y_train_all = stratified_take(x_train_all, y_train_all, CFG["quick_train_per_lang"], 0)
    x_test, y_test = stratified_take(x_test, y_test, CFG["quick_test_per_lang"], 0)

# stratified train / validation split
rng = np.random.RandomState(CFG["seed"])
by_lang = defaultdict(list)
for i, y in enumerate(y_train_all):
    by_lang[y].append(i)
val_idx = set()
for y in sorted(by_lang):
    ids = by_lang[y]
    val_idx.update(rng.choice(ids, size=max(1, int(round(len(ids) * CFG["val_frac"]))), replace=False).tolist())
x_tr = [x for i, x in enumerate(x_train_all) if i not in val_idx]
y_tr = [y for i, y in enumerate(y_train_all) if i not in val_idx]
x_va = [x for i, x in enumerate(x_train_all) if i in val_idx]
y_va = [y for i, y in enumerate(y_train_all) if i in val_idx]
print(f"train {len(x_tr):,} | val {len(x_va):,} | test {len(x_test):,}")

# %%
# Dataset statistics (Table: dataset)
char_lens = np.array([len(x) for x in x_train_all]); word_lens = np.array([len(x.split()) for x in x_train_all])
ds_stats = pd.DataFrame([
    ("Languages", len(LABELS)),
    ("Train paragraphs (official)", len(x_train_all)),
    ("  of which used for training", len(x_tr)),
    ("  of which validation", len(x_va)),
    ("Test paragraphs (official)", len(x_test)),
    ("Mean characters / paragraph", round(float(char_lens.mean()), 1)),
    ("Median characters / paragraph", int(np.median(char_lens))),
    ("Median whitespace tokens / paragraph", int(np.median(word_lens))),
    ("Distinct characters in train", len(set("".join(x_train_all)))),
], columns=["Statistic", "Value"])
ds_stats

# %% [markdown]
# ## 3. Character vocabulary and tokenisation
# Text is NFC-normalised and split into Unicode code points. Characters occurring fewer than
# `min_char_freq` times in the training split are mapped to `<unk>`. Id 0 is padding, id 1 is `<unk>`.
# The same rules are re-implemented in JavaScript for the browser demo (`web/app.js`).

# %%
PAD, UNK = 0, 1
char_counts = Counter(ch for x in x_tr for ch in x)
ITOS = ["<pad>", "<unk>"] + [c for c, n in sorted(char_counts.items(), key=lambda kv: (-kv[1], kv[0]))
                             if n >= CFG["min_char_freq"]]
STOI = {c: i for i, c in enumerate(ITOS)}
VOCAB_SIZE = len(ITOS)
covered = sum(n for c, n in char_counts.items() if c in STOI) / sum(char_counts.values())
print(f"vocabulary: {VOCAB_SIZE:,} symbols (char coverage on train {covered:.4%})")

def encode(s, max_len=None):
    ids = [STOI.get(ch, UNK) for ch in s]
    if max_len is not None:
        ids = ids[:max_len]
    return ids if ids else [UNK]   # never feed an empty sequence

# %% [markdown]
# ## 4. Model: lightweight character-level Transformer encoder
# Token embedding + learned absolute position embedding → *N* pre-LayerNorm Transformer encoder
# blocks (multi-head self-attention + GELU feed-forward, Vaswani et al., 2017) → final LayerNorm →
# masked mean pooling over non-padding positions → linear classifier over 235 languages.
# Attention is written explicitly (matmul + softmax with an additive padding mask) so that the
# model exports cleanly to ONNX and runs in `onnxruntime-web`.

# %%
class MHSA(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        assert d % h == 0
        self.h, self.dh = h, d // h
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(p)

    def forward(self, x, bias):                     # x: B,T,D   bias: B,1,1,T (0 or -1e4)
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4).unbind(0)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.dh)) + bias
        att = self.drop(att.softmax(dim=-1))
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        return self.out(y)

class Block(nn.Module):
    def __init__(self, d, h, ff, p):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MHSA(d, h, p)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(p), nn.Linear(ff, d))
        self.drop = nn.Dropout(p)

    def forward(self, x, bias):
        x = x + self.drop(self.attn(self.ln1(x), bias))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x

class CharTransformerLID(nn.Module):
    def __init__(self, vocab, n_classes, d_model, n_layers, n_heads, d_ff, max_len, dropout, **_):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02); nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, ids):                         # ids: B,T int64, 0 = padding
        T = ids.shape[1]
        keep = (ids != PAD).to(self.tok.weight.dtype)                       # B,T
        pos = torch.arange(T, device=ids.device)
        x = self.drop(self.tok(ids) + self.pos(pos).unsqueeze(0))
        bias = ((1.0 - keep) * -1e4).unsqueeze(1).unsqueeze(1)              # B,1,1,T
        for blk in self.blocks:
            x = blk(x, bias)
        x = self.norm(x)
        k = keep.unsqueeze(-1)
        pooled = (x * k).sum(1) / k.sum(1).clamp(min=1.0)
        return self.head(pooled)

def n_params(m):
    return sum(p.numel() for p in m.parameters())

for size, hp in MODEL_SIZES.items():
    m = CharTransformerLID(VOCAB_SIZE, len(LABELS), max_len=CFG["max_len"], dropout=CFG["dropout"], **hp)
    emb = m.tok.weight.numel() + m.pos.weight.numel()
    print(f"{size:6s} params {n_params(m):>10,}  (embeddings {emb:,}, non-embedding {n_params(m)-emb:,})")

# %% [markdown]
# ## 5. Training
# AdamW, linear warm-up (5 %) followed by cosine decay, label smoothing 0.1, gradient clipping 1.0,
# mixed precision on GPU. The checkpoint with the best validation accuracy is kept.
#
# **Length augmentation.** With probability `crop_prob`, a training example is replaced by a random
# contiguous crop of uniformly random length in [`min_crop`, `max_len`] characters; otherwise a random
# window of `max_len` characters is used. Evaluation always uses the first `max_len` characters.
# The `small_noaug` run disables the short crops (random `max_len` windows only) as an ablation.

# %%
class LIDDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, train, augment):
        self.ids = [np.array(encode(t), dtype=np.int64) for t in texts]
        self.y = np.array([LAB2ID[l] for l in labels], dtype=np.int64)
        self.train, self.augment = train, augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        ids, L, ML = self.ids[i], len(self.ids[i]), CFG["max_len"]
        if self.train:
            if self.augment and random.random() < CFG["crop_prob"]:
                n = random.randint(min(CFG["min_crop"], L), min(ML, L))
            else:
                n = min(ML, L)
            s = random.randint(0, L - n)
            ids = ids[s:s + n]
        else:
            ids = ids[:ML]
        return ids, self.y[i]

def collate(batch):
    T = max(len(b[0]) for b in batch)
    x = np.zeros((len(batch), T), dtype=np.int64)
    for j, (ids, _) in enumerate(batch):
        x[j, :len(ids)] = ids
    return torch.from_numpy(x), torch.tensor([b[1] for b in batch])

def seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s); random.seed(s)

@torch.no_grad()
def predict_logits(model, texts, batch_size=512, device=DEVICE):
    """Logits for a list of strings (first max_len characters). Batches are length-sorted."""
    model.eval()
    enc = [encode(t, CFG["max_len"]) for t in texts]
    order = np.argsort([len(e) for e in enc])
    out = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        x, _ = collate([(enc[i], 0) for i in idx])
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=CFG["amp"] and device.type == "cuda"):
            lg = model(x.to(device))
        out[idx] = lg.float().cpu().numpy()
    return out

TRAIN_KEYS = ["seed", "max_len", "min_char_freq", "val_frac", "batch_size", "epochs", "weight_decay",
              "warmup_frac", "label_smoothing", "dropout", "grad_clip", "amp", "crop_prob", "min_crop"]

def run_signature(size, augment):
    """Everything that defines a training run. Saved checkpoints are reused only if it matches exactly."""
    sig = dict(size=size, hp=MODEL_SIZES[size], augment=augment, vocab_size=VOCAB_SIZE, n_train=len(x_tr),
               quick=QUICK, **{k: CFG[k] for k in TRAIN_KEYS})
    if QUICK:
        sig["quick_max_steps"] = CFG["quick_max_steps"]
    return json.loads(json.dumps(sig))     # normalise types for comparison with the saved JSON

def save_atomic(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)

def train_run(run_name, size, augment):
    """Train one run. Finished runs are loaded from MODEL_DIR; an interrupted run resumes from its
    checkpoint (saved after every epoch) instead of starting over."""
    set_seed(CFG["seed"])
    hp, sig = MODEL_SIZES[size], run_signature(size, augment)
    final_path, meta_path = MODEL_DIR / f"{run_name}.pt", MODEL_DIR / f"{run_name}_meta.json"
    ckpt_path = MODEL_DIR / f"{run_name}_ckpt.pt"
    model = CharTransformerLID(VOCAB_SIZE, len(LABELS), max_len=CFG["max_len"],
                               dropout=CFG["dropout"], **hp).to(DEVICE)
    if final_path.exists() and meta_path.exists():
        meta = json.load(open(meta_path))
        if meta["signature"] == sig:
            model.load_state_dict(torch.load(final_path, map_location=DEVICE))
            print(f"[{run_name}] already trained - loaded {final_path.name} "
                  f"(best val_acc {meta['info']['best_val_acc']:.4f})")
            return model, meta["history"], meta["info"]
        print(f"[{run_name}] saved model has a different configuration - retraining")

    ds = LIDDataset(x_tr, y_tr, train=True, augment=augment)
    g = torch.Generator(); g.manual_seed(CFG["seed"])
    dl = torch.utils.data.DataLoader(ds, batch_size=CFG["batch_size"], shuffle=True, collate_fn=collate,
                                     num_workers=2 if ON_CLOUD else 0, worker_init_fn=seed_worker,
                                     generator=g, drop_last=True)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "pos" not in n and "tok" not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "pos" not in n and "tok" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": CFG["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=hp["lr"], betas=(0.9, 0.98))
    total = CFG["epochs"] * len(dl); warm = max(1, int(CFG["warmup_frac"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    use_amp = CFG["amp"] and DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
    y_va_ids = np.array([LAB2ID[l] for l in y_va])
    hist, best_acc, best_state, start_ep, prev_minutes = [], -1.0, None, 1, 0.0

    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck["signature"] == sig:
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
            g.set_state(ck["gen_state"]); torch.set_rng_state(ck["torch_rng"])
            random.setstate(ck["py_rng"]); np.random.set_state(ck["np_rng"])
            if torch.cuda.is_available() and ck.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all(ck["cuda_rng"])
            hist, best_acc, best_state = ck["hist"], ck["best_acc"], ck["best_state"]
            start_ep, prev_minutes = ck["epoch"] + 1, ck["minutes"]
            print(f"[{run_name}] resuming from checkpoint after epoch {ck['epoch']}")
        else:
            print(f"[{run_name}] checkpoint has a different configuration - starting over")

    t_start = time.time()
    for ep in range(start_ep, CFG["epochs"] + 1):
        model.train(); t0 = time.time(); tot_loss, n = 0.0, 0
        for step, (x, y) in enumerate(dl):
            if QUICK and step >= CFG["quick_max_steps"]:
                break
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
            scaler.step(opt); scaler.update(); sched.step()
            tot_loss += loss.item() * len(y); n += len(y)
        va_logits = predict_logits(model, x_va)
        va_acc = float((va_logits.argmax(1) == y_va_ids).mean())
        va_loss = float(F.cross_entropy(torch.from_numpy(va_logits), torch.from_numpy(y_va_ids)).item())
        hist.append(dict(run=run_name, epoch=ep, train_loss=tot_loss / n, val_loss=va_loss, val_acc=va_acc,
                         epoch_sec=time.time() - t0, lr=sched.get_last_lr()[0]))
        print(f"[{run_name}] epoch {ep:2d}  train_loss {tot_loss/n:.4f}  val_loss {va_loss:.4f}  "
              f"val_acc {va_acc:.4f}  ({time.time()-t0:.0f}s)")
        if va_acc > best_acc:
            best_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        save_atomic(dict(signature=sig, epoch=ep, model=model.state_dict(), opt=opt.state_dict(),
                         sched=sched.state_dict(), scaler=scaler.state_dict(), gen_state=g.get_state(),
                         torch_rng=torch.get_rng_state(), py_rng=random.getstate(), np_rng=np.random.get_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                         hist=hist, best_acc=best_acc, best_state=best_state,
                         minutes=prev_minutes + (time.time() - t_start) / 60), ckpt_path)
    model.load_state_dict(best_state)
    info = dict(run=run_name, size=size, augment=augment, params=n_params(model), best_val_acc=best_acc,
                best_epoch=int(np.argmax([h["val_acc"] for h in hist])) + 1,
                train_minutes=prev_minutes + (time.time() - t_start) / 60)
    save_atomic(best_state, final_path)
    json.dump(dict(signature=sig, history=hist, info=info), open(meta_path, "w"), indent=1)
    ckpt_path.unlink(missing_ok=True)
    return model, hist, info

models, histories, run_info = {}, [], {}
for run_name, (size, augment) in RUNS.items():
    m, h, info = train_run(run_name, size, augment)
    models[run_name], run_info[run_name] = m, info
    histories += h
hist_df = pd.DataFrame(histories)
hist_df.to_csv(OUT_DIR / "tables" / "training_history.csv", index=False)
pd.DataFrame(run_info.values())

# %% [markdown]
# ## 6. FastText baseline
# A supervised FastText classifier (Joulin et al., 2017) with character n-grams of length 1–4,
# trained on exactly the same training split. We also produce the compressed `.ftz` version
# with FastText's product quantization (`model.quantize`), which is FastText's own deployment format.

# %%
def ft_clean(s):
    return s.replace("\n", " ").replace("\r", " ")

ft_train_file = TMP_DIR / "ft_train.txt"
with open(ft_train_file, "w", encoding="utf-8") as f:
    for x, y in zip(x_tr, y_tr):
        f.write(f"__label__{y} {ft_clean(x)}\n")

# fastText initialises the input matrix in 10 fixed blocks but only fills `thread` of them
# (DenseMatrix::uniform). In 0.9.3 the matrix memory is no longer zeroed, so with fewer than 10 threads
# (Colab has 2 vCPUs) most of it is uninitialised garbage and training fails with "Encountered NaN".
# Using >= 10 threads initialises the whole matrix.
FT_THREADS = max(10, os.cpu_count())
ft_sig = json.loads(json.dumps(dict(FT_CFG=FT_CFG, FT_QUANT_CFG=FT_QUANT_CFG, n_train=len(x_tr), quick=QUICK)))
ft_meta_path = MODEL_DIR / "fasttext_meta.json"
ft_done = (ft_meta_path.exists() and (MODEL_DIR / "fasttext.bin").exists() and (MODEL_DIR / "fasttext.ftz").exists()
           and json.load(open(ft_meta_path))["signature"] == ft_sig)
if ft_done:
    ft_meta = json.load(open(ft_meta_path))
    print("FastText already trained - loading saved models")
else:
    # Safety net: if training still diverges, halve the learning rate and restart (rates tried are saved).
    ft_lr, ft_lr_tried = FT_CFG["lr"], []
    while True:
        ft_lr_tried.append(ft_lr)
        t0 = time.time()
        try:
            ft_model = fasttext.train_supervised(input=str(ft_train_file), thread=FT_THREADS, verbose=0,
                                                 **{**FT_CFG, "lr": ft_lr})
            break
        except RuntimeError as e:
            if "NaN" not in str(e) or ft_lr < 0.01:
                raise
            print(f"FastText diverged (NaN) with lr={ft_lr}; retrying with lr={ft_lr / 2}")
            ft_lr /= 2
    ft_train_min = (time.time() - t0) / 60
    print(f"FastText learning rate used: {ft_lr} ({FT_THREADS} threads)")
    ft_model.save_model(str(MODEL_DIR / "fasttext.bin"))
    t0 = time.time()
    ft_model.quantize(input=str(ft_train_file), thread=FT_THREADS, verbose=0, **FT_QUANT_CFG)
    ft_quant_min = (time.time() - t0) / 60
    ft_model.save_model(str(MODEL_DIR / "fasttext.ftz"))
    ft_meta = dict(signature=ft_sig, lr_tried=ft_lr_tried, lr_used=ft_lr, threads=FT_THREADS,
                   cpu_count=os.cpu_count(), train_minutes=ft_train_min, quantize_minutes=ft_quant_min)
    json.dump(ft_meta, open(ft_meta_path, "w"), indent=2)
ft_train_min, ft_quant_min = ft_meta["train_minutes"], ft_meta["quantize_minutes"]
json.dump({k: v for k, v in ft_meta.items() if k != "signature"},
          open(OUT_DIR / "fasttext_training.json", "w"), indent=2)
ft_models = {"fasttext_bin": fasttext.load_model(str(MODEL_DIR / "fasttext.bin")),
             "fasttext_ftz": fasttext.load_model(str(MODEL_DIR / "fasttext.ftz"))}
print(f"FastText trained in {ft_train_min:.1f} min, quantized in {ft_quant_min:.1f} min")

def ft_predict(ft, texts):
    """Top-1 label ids. Calls the C++ binding directly: fasttext's Python `predict` wrapper
    breaks under NumPy 2 (np.array(copy=False))."""
    labels, _ = ft.f.multilinePredict([ft_clean(t) for t in texts], 1, 0.0, "strict")
    return np.array([LAB2ID[l[0].replace("__label__", "")] if l else -1 for l in labels])

y_va_ids = np.array([LAB2ID[l] for l in y_va])
for k, ft in ft_models.items():
    print(k, "val acc", float((ft_predict(ft, x_va) == y_va_ids).mean()))

# %% [markdown]
# ## 7. ONNX export and int8 dynamic quantization (browser deployment)
# Each trained Transformer is exported to ONNX (opset 17, dynamic batch and sequence axes) and
# quantized with ONNX Runtime **dynamic quantization**: weights of `MatMul`/`Gather` (embedding)
# are stored as int8 with per-tensor scales; activations are quantized on the fly.
# We verify PyTorch↔ONNX logit parity on padded batches before quantizing.

# %%
def export_onnx(model, path):
    model = model.eval().cpu()
    dummy = torch.randint(2, VOCAB_SIZE, (2, 37), dtype=torch.int64)
    dummy[1, 20:] = PAD
    kw = dict(input_names=["input_ids"], output_names=["logits"], opset_version=CFG["onnx_opset"])
    try:
        torch.onnx.export(model, (dummy,), str(path), dynamo=False,
                          dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch"}}, **kw)
    except TypeError:   # very old torch without the `dynamo` argument
        torch.onnx.export(model, (dummy,), str(path),
                          dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch"}}, **kw)
    onnx.checker.check_model(onnx.load(str(path)))

def ort_session(path, threads=None):
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

def ort_logits(sess, texts, batch_size=64):
    enc = [encode(t, CFG["max_len"]) for t in texts]
    order = np.argsort([len(e) for e in enc])
    out = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        x, _ = collate([(enc[i], 0) for i in idx])
        out[idx] = sess.run(["logits"], {"input_ids": x.numpy()})[0]
    return out

parity_texts = x_va[:64] + ["a", "Hallo Welt", "東京都", "😀 emoji ok?", "  "]
onnx_paths, parity = {}, []
for run_name, model in models.items():
    p32, p8 = MODEL_DIR / f"{run_name}_fp32.onnx", MODEL_DIR / f"{run_name}_int8.onnx"
    export_onnx(model, p32)
    quantize_dynamic(str(p32), str(p8), weight_type=QuantType.QInt8)
    onnx_paths[run_name] = dict(fp32=p32, int8=p8)
    ref = predict_logits(model, parity_texts, device=torch.device("cpu"))
    l32 = ort_logits(ort_session(p32), parity_texts)
    l8 = ort_logits(ort_session(p8), parity_texts)
    parity.append(dict(run=run_name, max_abs_diff_fp32=float(np.abs(ref - l32).max()),
                       top1_agree_fp32=float((ref.argmax(1) == l32.argmax(1)).mean()),
                       max_abs_diff_int8=float(np.abs(ref - l8).max()),
                       top1_agree_int8=float((ref.argmax(1) == l8.argmax(1)).mean())))
    models[run_name].to(DEVICE)
parity_df = pd.DataFrame(parity)
parity_df.to_csv(OUT_DIR / "tables" / "onnx_parity.csv", index=False)
assert (parity_df["max_abs_diff_fp32"] < 1e-3).all(), "PyTorch / ONNX fp32 mismatch"
parity_df

# %% [markdown]
# ## 8. Evaluation sets
# * **Full test** – all 117,500 official test paragraphs (first `max_len` characters for the Transformer;
#   FastText is reported both on the full paragraph and on the same first `max_len` characters).
# * **Test subset** – stratified 20 paragraphs per language (4,700), used to compare PyTorch, ONNX fp32 and
#   ONNX int8 on identical inputs (CPU inference on all 117,500 paragraphs would be too slow on Colab).
# * **Short-text sets** – built once with a fixed seed and fed identically to all models:
#   * *words*: test paragraphs with ≥ 50 whitespace tokens; a random contiguous window of 50 tokens is
#     drawn once per paragraph and the k-word input is its first k tokens (k ∈ {1,2,3,5,10,20,50}).
#     The same paragraphs are used at every k, so the curve isolates the effect of length.
#     Languages written without spaces (e.g. Chinese, Japanese, Thai) rarely reach 50 tokens and are
#     therefore under-represented; the *characters* curve covers them.
#   * *characters*: test paragraphs with ≥ 200 characters; a random 200-character window is drawn once
#     and the k-character input is its first k characters (k ∈ {5,10,20,50,100,200}).
#   * at most `short_max_per_lang` paragraphs per language, so no language dominates.

# %%
y_test_ids = np.array([LAB2ID[l] for l in y_test])
rng = np.random.RandomState(CFG["seed"] + 1)
cand_w, cand_c = defaultdict(list), defaultdict(list)
for i, x in enumerate(x_test):
    if len(x.split()) >= max(CFG["word_lengths"]):
        cand_w[y_test[i]].append(i)
    if len(x) >= max(CFG["char_lengths"]):
        cand_c[y_test[i]].append(i)

def pick(cands):
    idx = []
    for y in sorted(cands):
        c = cands[y]
        idx += list(rng.choice(c, size=min(CFG["short_max_per_lang"], len(c)), replace=False))
    return sorted(int(i) for i in idx)

w_idx, c_idx = pick(cand_w), pick(cand_c)
Wmax, Cmax = max(CFG["word_lengths"]), max(CFG["char_lengths"])
w_windows = {}
for i in w_idx:
    toks = x_test[i].split(); s = rng.randint(0, len(toks) - Wmax + 1); w_windows[i] = toks[s:s + Wmax]
c_windows = {}
for i in c_idx:
    s = rng.randint(0, len(x_test[i]) - Cmax + 1); c_windows[i] = x_test[i][s:s + Cmax]
short_sets = {}
for k in CFG["word_lengths"]:
    short_sets[("words", k)] = ([" ".join(w_windows[i][:k]) for i in w_idx], y_test_ids[w_idx])
for k in CFG["char_lengths"]:
    short_sets[("chars", k)] = ([c_windows[i][:k] for i in c_idx], y_test_ids[c_idx])
sub_x, sub_y = stratified_take(x_test, y_test, CFG["test_sub_per_lang"], CFG["seed"] + 2)
sub_y_ids = np.array([LAB2ID[l] for l in sub_y])
print(f"words set: {len(w_idx)} paragraphs, {len({y_test[i] for i in w_idx})} languages | "
      f"chars set: {len(c_idx)} paragraphs, {len({y_test[i] for i in c_idx})} languages | "
      f"test subset: {len(sub_x)}")
json.dump({f"{a}_{k}": v[0][:5] for (a, k), v in short_sets.items()},
          open(OUT_DIR / "short_text_examples.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# %% [markdown]
# ## 9. Results: main comparison (full test set)

# %%
def metrics(y_true, y_pred):
    return dict(accuracy=accuracy_score(y_true, y_pred),
                macro_f1=f1_score(y_true, y_pred, average="macro", labels=np.arange(len(LABELS)), zero_division=0))

test_preds = {}
for run_name, model in models.items():
    test_preds[run_name] = predict_logits(model, x_test).argmax(1)
for k, ft in ft_models.items():
    test_preds[k] = ft_predict(ft, x_test)
    # same input budget as the Transformer (first max_len characters) for a like-for-like comparison
    test_preds[f"{k}_trunc"] = ft_predict(ft, [x[:CFG["max_len"]] for x in x_test])

DISPLAY = {"tiny_aug": "Transformer-tiny", "small_aug": "Transformer-small", "base_aug": "Transformer-base",
           "small_noaug": "Transformer-small (no crop aug.)", "fasttext_bin": "FastText (.bin)",
           "fasttext_ftz": "FastText (.ftz, quantized)",
           "fasttext_bin_trunc": f"FastText (.bin), first {CFG['max_len']} chars",
           "fasttext_ftz_trunc": f"FastText (.ftz), first {CFG['max_len']} chars"}
rows = []
for k, pred in test_preds.items():
    r = dict(model=DISPLAY[k], key=k, **metrics(y_test_ids, pred))
    if k in run_info:
        r.update(params=run_info[k]["params"], best_epoch=run_info[k]["best_epoch"],
                 train_minutes=run_info[k]["train_minutes"])
    elif k == "fasttext_bin":
        r.update(train_minutes=ft_train_min)
    rows.append(r)
main_df = pd.DataFrame(rows)
main_df.to_csv(OUT_DIR / "tables" / "main_results.csv", index=False)
main_df

# %% [markdown]
# ## 10. Extension 2 – accuracy vs. input length

# %%
# int8 ONNX (CPU) is evaluated for the shipped model only – CPU inference for every run would be slow on Colab
ort_int8 = {CFG["ship_run"]: ort_session(onnx_paths[CFG["ship_run"]]["int8"])}
short_rows = []
for (unit, k), (texts, ys) in short_sets.items():
    preds = {r: predict_logits(m, texts).argmax(1) for r, m in models.items()}
    preds.update({f"{r}_int8": ort_logits(s, texts).argmax(1) for r, s in ort_int8.items()})
    preds.update({f: ft_predict(ft, texts) for f, ft in ft_models.items()})
    for name, p in preds.items():
        short_rows.append(dict(unit=unit, length=k, model=name, n=len(ys), **metrics(ys, p)))
short_df = pd.DataFrame(short_rows)
short_df.to_csv(OUT_DIR / "tables" / "accuracy_vs_length.csv", index=False)
short_df.pivot_table(index=["unit", "length"], columns="model", values="accuracy").round(4)

# %% [markdown]
# ## 11. Extension 1 & 3 – size, speed and quantization
# Latency is measured on the CPU of the runtime with **1 thread** for every model, per single input
# (batch size 1), after a warm-up pass; we report the median over `bench_repeats` repeats of the mean
# per-input latency over `bench_n` inputs. Two input regimes are timed: *paragraph* (first 256 characters
# of a test paragraph) and *short* (20 characters). GPU throughput of the PyTorch model is reported separately.

# %%
def fsize_mb(p):
    return os.path.getsize(p) / 2**20

torch.set_num_threads(CFG["bench_threads"])
bench_rng = np.random.RandomState(CFG["seed"] + 3)
bidx = bench_rng.choice(len(sub_x), size=min(CFG["bench_n"], len(sub_x)), replace=False)
bench_inputs = {"paragraph": [sub_x[i][:CFG["max_len"]] for i in bidx],
                "short": [sub_x[i][:20] for i in bidx]}

def time_fn(fn, inputs):
    for t in inputs[:20]:
        fn(t)                                   # warm-up
    reps = []
    for _ in range(CFG["bench_repeats"]):
        t0 = time.perf_counter()
        for t in inputs:
            fn(t)
        reps.append((time.perf_counter() - t0) / len(inputs) * 1000)
    return float(np.median(reps))

bench_rows = []
cpu = torch.device("cpu")
for run_name, model in models.items():
    mcpu = CharTransformerLID(VOCAB_SIZE, len(LABELS), max_len=CFG["max_len"], dropout=CFG["dropout"],
                              **MODEL_SIZES[RUNS[run_name][0]])
    mcpu.load_state_dict(torch.load(MODEL_DIR / f"{run_name}.pt", map_location="cpu")); mcpu.eval()
    s32 = ort_session(onnx_paths[run_name]["fp32"], CFG["bench_threads"])
    s8 = ort_session(onnx_paths[run_name]["int8"], CFG["bench_threads"])
    variants = {
        "PyTorch fp32": (lambda t, m=mcpu: m(torch.tensor([encode(t, CFG["max_len"])])), MODEL_DIR / f"{run_name}.pt"),
        "ONNX fp32": (lambda t, s=s32: s.run(None, {"input_ids": np.array([encode(t, CFG["max_len"])], dtype=np.int64)}),
                      onnx_paths[run_name]["fp32"]),
        "ONNX int8": (lambda t, s=s8: s.run(None, {"input_ids": np.array([encode(t, CFG["max_len"])], dtype=np.int64)}),
                      onnx_paths[run_name]["int8"]),
    }
    sub_acc = {"PyTorch fp32": float((predict_logits(model, sub_x).argmax(1) == sub_y_ids).mean()),
               "ONNX fp32": float((ort_logits(s32, sub_x).argmax(1) == sub_y_ids).mean()),
               "ONNX int8": float((ort_logits(s8, sub_x).argmax(1) == sub_y_ids).mean())}
    for vname, (fn, path) in variants.items():
        with torch.inference_mode():
            lat = {reg: time_fn(fn, inp) for reg, inp in bench_inputs.items()}
        bench_rows.append(dict(model=DISPLAY[run_name], key=run_name, variant=vname, params=run_info[run_name]["params"],
                               size_mb=fsize_mb(path), test_subset_acc=sub_acc[vname],
                               latency_ms_paragraph=lat["paragraph"], latency_ms_short=lat["short"]))
for k, ft in ft_models.items():
    fn = lambda t, ft=ft: ft.f.predict(ft_clean(t), 1, 0.0, "strict")
    lat = {reg: time_fn(fn, inp) for reg, inp in bench_inputs.items()}
    bench_rows.append(dict(model=DISPLAY[k], key=k, variant="FastText", params=None,
                           size_mb=fsize_mb(MODEL_DIR / ("fasttext.bin" if k == "fasttext_bin" else "fasttext.ftz")),
                           test_subset_acc=float((ft_predict(ft, sub_x) == sub_y_ids).mean()),
                           latency_ms_paragraph=lat["paragraph"], latency_ms_short=lat["short"]))
torch.set_num_threads(os.cpu_count())
bench_df = pd.DataFrame(bench_rows)
bench_df["throughput_per_s_paragraph"] = 1000 / bench_df["latency_ms_paragraph"]
bench_df.to_csv(OUT_DIR / "tables" / "size_speed_quantization.csv", index=False)

# GPU throughput (batched) for reference
gpu_rows = []
if DEVICE.type == "cuda":
    for run_name, model in models.items():
        texts = x_test[:20000]
        predict_logits(model, texts[:2000]); torch.cuda.synchronize()
        t0 = time.perf_counter(); predict_logits(model, texts); torch.cuda.synchronize()
        gpu_rows.append(dict(run=run_name, gpu=torch.cuda.get_device_name(0),
                             paragraphs_per_s=len(texts) / (time.perf_counter() - t0)))
pd.DataFrame(gpu_rows).to_csv(OUT_DIR / "tables" / "gpu_throughput.csv", index=False)
bench_df.round(4)

# %% [markdown]
# ## 12. Error analysis (best Transformer)

# %%
best_run = max(run_info, key=lambda r: run_info[r]["best_val_acc"])   # selected on validation, not test
pred = test_preds[best_run]
f1s = f1_score(y_test_ids, pred, average=None, labels=np.arange(len(LABELS)), zero_division=0)
per_lang = pd.DataFrame({"label": LABELS, "language": [NAME.get(l, l) for l in LABELS], "f1": f1s,
                         "f1_fasttext": f1_score(y_test_ids, test_preds["fasttext_bin"], average=None,
                                                 labels=np.arange(len(LABELS)), zero_division=0)})
per_lang.sort_values("f1").to_csv(OUT_DIR / "tables" / f"per_language_f1_{best_run}.csv", index=False)
conf = Counter((LABELS[t], LABELS[p]) for t, p in zip(y_test_ids, pred) if t != p)
conf_df = pd.DataFrame([dict(true=NAME.get(t, t), predicted=NAME.get(p, p), true_code=t, pred_code=p, count=c)
                        for (t, p), c in conf.most_common(25)])
conf_df.to_csv(OUT_DIR / "tables" / f"top_confusions_{best_run}.csv", index=False)
print("best run:", best_run)
conf_df.head(15)

# %% [markdown]
# ## 13. Figures

# %%
# Fixed colour per model (identity never changes between figures); int8 = same colour, dashed.
COLORS = {"small_aug": "#2a78d6", "fasttext_bin": "#eb6834", "tiny_aug": "#1baf7a", "base_aug": "#6250d6",
          "small_noaug": "#eda100", "fasttext_ftz": "#e87ba4"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "figure.facecolor": "white"})
FIG = OUT_DIR / "figures"

def save(fig, name):
    fig.savefig(FIG / f"{name}.png"); fig.savefig(FIG / f"{name}.pdf")

# 13.1 training curves
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for r in RUNS:
    h = hist_df[hist_df.run == r]
    axes[0].plot(h.epoch, h.train_loss, color=COLORS[r], lw=2, label=DISPLAY[r])
    axes[1].plot(h.epoch, h.val_acc * 100, color=COLORS[r], lw=2, marker="o", ms=4, label=DISPLAY[r])
axes[0].set(xlabel="Epoch", ylabel="Training loss (label-smoothed CE)", title="Training loss")
axes[1].set(xlabel="Epoch", ylabel="Validation accuracy (%)", title="Validation accuracy")
axes[1].legend(loc="lower right")
save(fig, "fig_training_curves"); plt.show()

# 13.2 accuracy vs length (words / chars)
for unit, xlabel in (("words", "Input length (whitespace tokens)"), ("chars", "Input length (characters)")):
    fig, ax = plt.subplots(figsize=(8.4, 4))
    d = short_df[short_df.unit == unit]
    for key in ["fasttext_bin", "fasttext_ftz", "tiny_aug", "small_aug", "base_aug", "small_noaug"]:
        dd = d[d.model == key].sort_values("length")
        ax.plot(dd.length, dd.accuracy * 100, color=COLORS[key], lw=2, marker="o", ms=5, label=DISPLAY[key])
    dd = d[d.model == f"{CFG['ship_run']}_int8"].sort_values("length")
    ax.plot(dd.length, dd.accuracy * 100, color=COLORS[CFG["ship_run"]], lw=1.5, ls="--",
            label=DISPLAY[CFG["ship_run"]] + " int8 (ONNX)")
    ax.set_xscale("log"); ax.set_xticks(CFG[f"{'word' if unit == 'words' else 'char'}_lengths"])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    n_par = int(d.n.iloc[0])
    ax.set(xlabel=xlabel, ylabel="Accuracy (%)", ylim=(0, 100),
           title=f"Accuracy vs. input length ({unit}, n = {n_par:,} paragraphs)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    save(fig, f"fig_accuracy_vs_{unit}"); plt.show()

# 13.3 size vs accuracy (log size). Colour = model, marker = format; a thin line joins the uncompressed
# and the compressed file of the same model (fp32 -> int8, .bin -> .ftz).
from matplotlib.lines import Line2D
fig, ax = plt.subplots(figsize=(8.4, 4))
MARK = {"PyTorch fp32": "o", "ONNX int8": "D", "FastText": "^"}
bsel = bench_df[bench_df.variant != "ONNX fp32"]
for key, grp in bsel.groupby("key", sort=False):
    pair = grp.sort_values("size_mb")
    ax.plot(pair.size_mb, pair.test_subset_acc * 100, color=COLORS[key], lw=1, alpha=0.6, zorder=2)
    for _, r in grp.iterrows():
        ax.scatter(r["size_mb"], r["test_subset_acc"] * 100, s=70, marker=MARK[r["variant"]], color=COLORS[key],
                   edgecolor="white", linewidth=1.5, zorder=3)
ft = bsel[bsel.variant == "FastText"].sort_values("size_mb")       # join .ftz and .bin as one model
ax.plot(ft.size_mb, ft.test_subset_acc * 100, color=COLORS["fasttext_bin"], lw=1, alpha=0.6, zorder=2)
handles = [Line2D([], [], color=COLORS[k], marker="o", ls="", ms=7, label=DISPLAY[k])
           for k in ["tiny_aug", "small_aug", "base_aug", "small_noaug", "fasttext_bin", "fasttext_ftz"]]
handles += [Line2D([], [], color=INK2, marker=m, ls="", ms=7, label=lab)
            for lab, m in [("PyTorch fp32", "o"), ("ONNX int8", "D"), ("FastText file", "^")]]
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
ax.set_xscale("log")
ax.set(xlabel="Model file size on disk (MB, log scale)", ylabel="Accuracy on test subset (%)",
       title="Model size vs. accuracy")
save(fig, "fig_size_vs_accuracy"); plt.show()

# 13.4 latency
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
b = bench_df[bench_df.variant != "ONNX fp32"].copy()
b["label"] = b.apply(lambda r: DISPLAY[r["key"]].replace("Transformer-", "T-") +
                     ("" if r["variant"] == "FastText" else f" [{r['variant']}]"), axis=1)
b = b.sort_values("latency_ms_paragraph")
for ax, col, title in ((axes[0], "latency_ms_paragraph", "Paragraph input (≤ 256 chars)"),
                       (axes[1], "latency_ms_short", "Short input (20 chars)")):
    ax.barh(b.label, b[col], color=[COLORS[k] for k in b.key], height=0.6,
            hatch=["//" if v == "ONNX int8" else "" for v in b.variant], edgecolor="white")
    for y, v in enumerate(b[col]):
        ax.text(v, y, f" {v:.3g}", va="center", fontsize=7, color=INK2)
    ax.set_xscale("log")   # FastText is ~100x faster; a linear axis would hide its bars
    ax.set(xlabel="Latency per input, 1 CPU thread (ms, log scale)", title=title); ax.grid(axis="y", visible=False)
save(fig, "fig_latency"); plt.show()

# 13.5 worst languages
fig, ax = plt.subplots(figsize=(6.4, 5))
w = per_lang.sort_values("f1").head(20).iloc[::-1]
yy = np.arange(len(w))
ax.barh(yy + 0.2, w.f1, height=0.38, color=COLORS[best_run], label=DISPLAY[best_run])
ax.barh(yy - 0.2, w.f1_fasttext, height=0.38, color=COLORS["fasttext_bin"], label=DISPLAY["fasttext_bin"])
ax.set_yticks(yy, [f"{n} ({c})" for n, c in zip(w.language, w.label)], fontsize=8)
ax.set(xlabel="F1 score", xlim=(0, 1))
ax.set_title("20 hardest languages (lowest Transformer F1)", pad=26)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8); ax.grid(axis="y", visible=False)
save(fig, "fig_hardest_languages"); plt.show()

# %% [markdown]
# ## 14. Tables for the report (Markdown) and browser-demo files

# %%
def md_table(df, floatfmt=4):
    df = df.copy()
    cols = list(df.columns)
    def fmt(v):
        if isinstance(v, float):
            return "" if math.isnan(v) else f"{v:.{floatfmt}f}"
        return str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)

with open(OUT_DIR / "tables" / "all_tables.md", "w", encoding="utf-8") as f:
    f.write("## Dataset\n\n" + md_table(ds_stats) + "\n\n")
    f.write("## Main results (full test set)\n\n" + md_table(main_df.drop(columns=["key"])) + "\n\n")
    f.write("## Size, speed, quantization\n\n" + md_table(bench_df.drop(columns=["key"])) + "\n\n")
    f.write("## Accuracy vs. length\n\n" +
            md_table(short_df.pivot_table(index=["unit", "length"], columns="model", values="accuracy").reset_index()) + "\n\n")
    f.write("## ONNX parity\n\n" + md_table(parity_df, 6) + "\n\n")
    f.write("## Top confusions\n\n" + md_table(conf_df) + "\n\n")
    if gpu_rows:
        f.write("## GPU throughput\n\n" + md_table(pd.DataFrame(gpu_rows), 1) + "\n")

# Browser demo assets: int8 model, vocabulary, labels, and test vectors for JS/Python parity
ship = CFG["ship_run"]
shutil.copy(onnx_paths[ship]["int8"], WEB_DIR / "model_int8.onnx")
json.dump(dict(itos=ITOS, max_len=CFG["max_len"], pad=PAD, unk=UNK, normalization=CFG["unicode_normalization"]),
          open(WEB_DIR / "vocab.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump([dict(code=l, name=NAME.get(l, l)) for l in LABELS],
          open(WEB_DIR / "labels.json", "w", encoding="utf-8"), ensure_ascii=False)
tv_texts = ["The quick brown fox jumps over the lazy dog.", "Acesta este un test scurt în limba română.",
            "Der schnelle braune Fuchs springt über den faulen Hund.", "東京は日本の首都です。",
            "Быстрая коричневая лиса", "مرحبا بالعالم", "नमस्ते दुनिया", "😀👍 ok", "éte",
            "", "a", sub_x[0][:120], sub_x[1][:40]]
s8 = ort_session(onnx_paths[ship]["int8"])
tv_logits = s8.run(None, {"input_ids": np.array([encode(norm(tv_texts[0]), CFG["max_len"])])})[0]
vectors = []
for t in tv_texts:
    ids = encode(norm(t), CFG["max_len"])
    lg = s8.run(None, {"input_ids": np.array([ids], dtype=np.int64)})[0][0]
    vectors.append(dict(text=t, ids=ids, top5=[LABELS[i] for i in np.argsort(-lg)[:5]], logits=lg.tolist()))
json.dump(vectors, open(WEB_DIR / "test_vectors.json", "w", encoding="utf-8"), ensure_ascii=False)
print("web assets:", sorted(p.name for p in WEB_DIR.iterdir()), f"model {fsize_mb(WEB_DIR / 'model_int8.onnx'):.2f} MB")

# %% [markdown]
# ## 15. Package results

# %%
from importlib import metadata

def dist_version(*names):
    for n in names:
        try:
            return f"{n}=={metadata.version(n)}"
        except metadata.PackageNotFoundError:
            pass

env = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
           onnx=onnx.__version__, onnxruntime=ort.__version__, fasttext=dist_version("fasttext-wheel", "fasttext"),
           platform=platform.platform(),
           cpu_count=os.cpu_count(), gpu=torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None,
           quick=QUICK, timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
json.dump(env, open(OUT_DIR / "environment.json", "w"), indent=2)
pd.DataFrame(run_info.values()).to_csv(OUT_DIR / "tables" / "runs.csv", index=False)
zip_out = (WORK if IN_KAGGLE else ROOT) / "results.zip"
shutil.make_archive(str(zip_out.with_suffix("")), "zip", OUT_DIR)
if WORK != ROOT and not IN_KAGGLE:
    shutil.copy(zip_out, WORK / "results.zip")      # also keep a copy on Google Drive
print(f"Saved {zip_out} ({fsize_mb(zip_out):.1f} MB)")
if IN_COLAB:
    from google.colab import files
    files.download(str(zip_out))
