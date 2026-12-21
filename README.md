# Language Identification on WiLI-2018 with a Lightweight Character-Level Transformer

Deep-learning course project. A family of small character-level Transformer encoders is trained
to identify the language of a text among the **235 languages of WiLI-2018**, and compared with a
**FastText** baseline. Three extensions are studied:

1. **Speed and size** – Transformer vs. FastText (parameters, file size, CPU latency, throughput).
2. **Short inputs** – how accuracy degrades from 50 words down to 1 word (and 200 → 5 characters).
3. **Quantization for the browser** – ONNX export + int8 dynamic quantization, run client-side
   with `onnxruntime-web` ([`web/`](web/)).

| Notebook (Colab) | Web demo |
|---|---|
| [Open in Colab](https://colab.research.google.com/github/Alexandru210/language-identification-wili/blob/main/LangID_WiLI2018.ipynb) | [https://alexandru210.github.io/language-identification-wili/web/](https://alexandru210.github.io/language-identification-wili/web/) |

## Repository layout

```
LangID_WiLI2018.ipynb   complete experiment (generated from src/langid_wili.py)
src/langid_wili.py      same code as a percent-format script (`# %%` cells)
src/build_notebook.py   converts the script into the notebook
src/regen_figures.py    redraws the figures from the CSV tables, without training
src/everyday_sentences.py  16 everyday sentences outside Wikipedia (qualitative test)
web/                    static browser demo (index.html, app.js + model files from the run)
results/                tables, figures and logs of the reported run (Kaggle, Tesla T4)
report/                 technical report (Word, Romanian)
presentation/           15-minute presentation (PowerPoint, Romanian)
```

## Reproducing the results

1. Open `LangID_WiLI2018.ipynb` on one of the two platforms:
   - **Kaggle** (used for the reported results): *Create → New Notebook → File → Import Notebook*. In the
     right-hand panel set *Accelerator: GPU T4* and *Internet: On* (needs a phone-verified account).
   - **Google Colab**: link above, then **Runtime → Change runtime type → T4 GPU**.
2. Start it: on Kaggle **Save Version → Save & Run All (Commit)**, which continues with the browser closed;
   on Colab **Runtime → Run all**, keeping the tab open.
3. The notebook:
   - installs the pinned extra packages (`onnx 1.23.2`, `onnxruntime 1.32.0`, `onnxscript 0.7.2`,
     official fastText 0.9.2 wheel, or 0.9.3 from source on Python ≥ 3.13);
   - downloads WiLI-2018 from Zenodo (DOI [10.5281/zenodo.841984](https://doi.org/10.5281/zenodo.841984));
   - trains 4 Transformer runs and the FastText baseline, exports and quantizes the ONNX models,
     runs all evaluations and benchmarks, draws the figures;
   - writes `results.zip` (Kaggle: **Output** tab; Colab: downloaded automatically).

   Training the four Transformers took about 116 minutes in total on a Tesla T4.
4. All hyper-parameters and seeds are in the **Configuration** cell and are saved to
   `results/config.json`; software versions and hardware go to `results/environment.json`.
5. For a quick check that everything installs and runs, set `QUICK = True` in the Configuration
   cell first (a few minutes; the numbers are meaningless).

**Reproducibility limits.** Seeds are fixed (one seed per run). GPU training with mixed precision and
multi-threaded FastText training are not bit-exact, so re-runs reproduce the numbers closely but not
digit for digit. CPU latencies depend on the machine; `results/environment.json` records it.

A smoke test of the full pipeline on a tiny subset (not for reporting) runs on any CPU:

```bash
pip install torch numpy pandas matplotlib scikit-learn onnx==1.23.2 onnxruntime==1.32.0 onnxscript==0.7.2 fasttext-wheel==0.9.2
```

```bash
LANGID_QUICK=1 python src/langid_wili.py
```

To redraw the figures from the published tables, without training (needs NumPy, pandas, Matplotlib):

```bash
python src/regen_figures.py results/
```

To repeat the everyday-sentence test with the model of the demo (needs NumPy, ONNX Runtime). The
published table also contains Transformer-base, whose `base_aug_int8.onnx` is written by the notebook to
`models/`; pass its path as a second argument to include it:

```bash
python src/everyday_sentences.py web
```

To regenerate the notebook after editing the script:

```bash
python src/build_notebook.py
```

## Outputs (`results/`)

| File | Content |
|---|---|
| `tables/main_results.csv` | accuracy and macro-F1 on the full test set (117,500 paragraphs) |
| `tables/accuracy_vs_length.csv` | accuracy for 1–50 words and 5–200 characters, every model |
| `tables/size_speed_quantization.csv` | parameters, file size, 1-thread CPU latency, accuracy of fp32 / int8 |
| `tables/onnx_parity.csv` | PyTorch vs. ONNX fp32 / int8 logit differences |
| `tables/per_language_f1_*.csv`, `tables/top_confusions_*.csv` | error analysis |
| `tables/training_history.csv`, `tables/runs.csv` | training curves and run summaries |
| `tables/everyday_sentences.csv` | predictions for 16 everyday sentences (written by `src/everyday_sentences.py`) |
| `tables/browser_parity.csv` | result of the parity check in the browser demo |
| `tables/all_tables.md` | the notebook's tables in Markdown |
| `figures/*.png`, `figures/*.pdf` | figures for the report and slides |
| `web/` | `model_int8.onnx`, `vocab.json`, `labels.json`, `test_vectors.json` (written by a new run; the files of the reported run are in [`web/`](web/)) |

## Running the web demo

The model files of the reported run are already in `web/` (after a new run, copy the four files from
`results/web/`). Serve the folder, because a `file://` page cannot fetch the model:

```bash
python -m http.server 8000 --directory web
```

Open `http://localhost:8000` and press **Run Python ↔ browser parity check**: it re-tokenises the
test strings in JavaScript and compares token ids and logits with the values computed in Python.
Token ids and the top-1 language must match exactly; logits may differ by a few hundredths because
int8 activations are quantized at run time and the WASM kernels round differently from the native
CPU kernels (PASS threshold: max |Δlogit| < 0.1).
The **Common languages only** switch restricts the output to the 42 languages in
`web/common_languages.json` and renormalises the probabilities; the model itself is unchanged.

For GitHub Pages, enable Pages on the repository (branch `main`, root) and open `/web/`.

## Method in one paragraph

Text is NFC-normalised and split into Unicode code points (vocabulary: characters seen ≥ 3 times in
training; the rest map to `<unk>`). The model is token + learned position embeddings, *N* pre-LN
Transformer encoder blocks, masked mean pooling and a linear layer over 235 classes. Three sizes are
trained (tiny / small / base) with random-length crop augmentation, plus a small model without it as an
ablation. FastText (char n-grams 1–4) is trained on exactly the same split and also compressed to
`.ftz`. The Transformers are exported to ONNX (opset 17) and quantized with ONNX Runtime dynamic int8
quantization.

## Data and licence

WiLI-2018 – Martin Thoma, *The WiLI benchmark dataset for written language identification*, 2018,
[arXiv:1801.07779](https://arxiv.org/abs/1801.07779); data under ODC-ODbL.
