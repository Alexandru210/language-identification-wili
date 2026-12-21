"""Small qualitative test outside Wikipedia: 16 hand-written everyday sentences in 11 languages.

Usage:  python src/everyday_sentences.py web [base_aug_int8.onnx]

For each int8 Transformer it reports the top-1 language (a) over all 235 classes and (b) restricted to
the languages in web/common_languages.json, which is what the demo's "Common languages only" switch does.
Writes results/tables/everyday_sentences.csv. 16 sentences are an illustration, not a benchmark.
"""
import csv, json, sys, unicodedata
from pathlib import Path

import numpy as np
import onnxruntime as ort

WEB = Path(sys.argv[1])
MODELS = {"Transformer-small (int8)": WEB / "model_int8.onnx"}
if len(sys.argv) > 2:
    MODELS["Transformer-base (int8)"] = Path(sys.argv[2])
load = lambda name: json.loads((WEB / name).read_text(encoding="utf-8"))
vocab, labels, common = load("vocab.json"), [l["code"] for l in load("labels.json")], set(load("common_languages.json"))
stoi = {c: i for i, c in enumerate(vocab["itos"])}

def encode(text):
    chars = unicodedata.normalize(vocab["normalization"], text)[:vocab["max_len"]]
    return [stoi.get(c, vocab["unk"]) for c in chars] or [vocab["unk"]]

SENTENCES = [
    ("ron", "Acesta este un proiect de identificare a limbii."),
    ("ron", "Ma duc la magazin sa cumpar paine."),          # typed without diacritics
    ("ron", "Mă duc la magazin să cumpăr pâine."),
    ("eng", "The weather is nice today and we are going to the park."),
    ("eng", "I would like to order a pizza please."),
    ("deu", "Der Hund läuft schnell über die Straße."),
    ("deu", "Ich habe heute keine Zeit, vielleicht morgen."),
    ("spa", "La vida es bella cuando estás con tus amigos."),
    ("spa", "¿Dónde está la estación de tren?"),
    ("fra", "Je voudrais un café, s'il vous plaît."),
    ("ita", "Vorrei prenotare un tavolo per due persone."),
    ("por", "Eu gosto muito de ler livros à noite."),
    ("rus", "Привет, как у тебя дела?"),
    ("nld", "Ik woon al tien jaar in Amsterdam."),
    ("tur", "Bugün hava çok güzel."),
    ("hun", "Nagyon szeretem a magyar ételeket."),
]

rows = []
for name, path in MODELS.items():
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for true, text in SENTENCES:
        z = session.run(None, {"input_ids": np.array([encode(text)], dtype=np.int64)})[0][0]
        order = [labels[i] for i in np.argsort(-z)]
        rows.append(dict(model=name, true=true, sentence=text, pred_all_235=order[0],
                         pred_common_only=next(c for c in order if c in common)))
    mine = [r for r in rows if r["model"] == name]
    print(name, "| all classes:", sum(r["pred_all_235"] == r["true"] for r in mine), "/", len(mine),
          "| common only:", sum(r["pred_common_only"] == r["true"] for r in mine), "/", len(mine))

out = Path(__file__).resolve().parent.parent / "results" / "tables" / "everyday_sentences.csv"
with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("written:", out.name)
