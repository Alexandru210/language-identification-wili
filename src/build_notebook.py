"""Convert the percent-format source `langid_wili.py` into the Colab notebook.

Usage:  python src/build_notebook.py
Cells are separated by lines starting with `# %%`; `# %% [markdown]` starts a Markdown cell
whose lines are written as `# text`.
"""
from pathlib import Path
import nbformat

HERE = Path(__file__).resolve().parent
src = (HERE / "langid_wili.py").read_text(encoding="utf-8")
out = HERE.parent / "LangID_WiLI2018.ipynb"

cells, kind, buf = [], None, []

def flush():
    text = "\n".join(buf).strip("\n")
    if kind == "markdown":
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
        cells.append(nbformat.v4.new_markdown_cell(text))
    elif kind == "code" and text.strip():
        cells.append(nbformat.v4.new_code_cell(text))

for line in src.splitlines():
    if line.startswith("# %%"):
        if kind:
            flush()
        kind, buf = ("markdown" if "[markdown]" in line else "code"), []
    else:
        buf.append(line)
flush()

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata.update({
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4"},
})
nbformat.write(nb, out)
print(f"wrote {out} ({len(cells)} cells)")
