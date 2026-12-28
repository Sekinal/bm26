"""Generate notebooks/bm26_colab.ipynb: `uv run python notebooks/build_notebook.py`."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUTPUT = Path(__file__).with_name("bm26_colab.ipynb")

CELLS: list[tuple[str, str]] = [
    (
        "markdown",
        """# BM26: distill a neural reranker into a one-line ranking law

This notebook runs the complete experiment. It distills **Qwen3-Reranker-4B** into symbolic
equations with **PySR**, locks them on 3 diverse source domains (NFCorpus medical, FiQA finance,
CQADupStack Android/Unix tech forums), and evaluates them zero-shot on 5 unseen BEIR collections
(SciFact, TREC-COVID, ArguAna, SCIDOCS, CQADupStack Programmers).

Choose **Runtime > Change runtime type > GPU** first. Every phase stores its results in the
artifacts directory and reuses them, so you can rerun the notebook after a disconnect.""",
    ),
    (
        "code",
        """#@title Settings
MOUNT_DRIVE = True  #@param {type:"boolean"}
#@markdown Git URL of the project, or empty to use `PROJECT_DIR` (for example a Drive folder).
REPO_URL = ""  #@param {type:"string"}
PROJECT_DIR = "/content/drive/MyDrive/bm26"  #@param {type:"string"}
TEACHER_MODEL = "Qwen/Qwen3-Reranker-4B"  #@param {type:"string"}
#@markdown Queries sampled per dataset split; 0 uses all of them (many GPU hours).
MAX_QUERIES = 300  #@param {type:"integer"}
#@markdown PySR iterations per search; there are two searches per term mode, else one.
NITERATIONS = 80  #@param {type:"integer"}""",
    ),
    (
        "code",
        """#@title Hardware and storage
import shutil
import subprocess
from pathlib import Path

HAS_GPU = shutil.which("nvidia-smi") is not None
if HAS_GPU:
    query = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
    print("GPU:", subprocess.run(query, capture_output=True, text=True).stdout.strip())
else:
    print("No GPU found. Scoring with a 4B teacher will be impractically slow.")

if MOUNT_DRIVE:
    from google.colab import drive

    drive.mount("/content/drive")
    ARTIFACTS = Path("/content/drive/MyDrive/bm26_artifacts")
else:
    ARTIFACTS = Path("/content/bm26_artifacts")
ARTIFACTS.mkdir(parents=True, exist_ok=True)
print("Artifacts:", ARTIFACTS)""",
    ),
    (
        "code",
        """#@title Install uv and BM26
def run(*command, cwd=None):
    \"\"\"Run a command, streaming its output, and stop the notebook if it fails.\"\"\"
    import os

    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UV_SYSTEM_PYTHON", "UV_PIP_SYSTEM_PYTHON")
    }
    env["MPLBACKEND"] = "Agg"
    process = subprocess.Popen(
        [str(part) for part in command],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    for line in process.stdout:
        print(line, end="")
    if process.wait() != 0:
        raise RuntimeError(f"Command failed: {' '.join(map(str, command))}")


run("pip", "install", "-q", "uv")
WORKDIR = Path("/content/bm26")
if not WORKDIR.exists():
    zip_bundle = Path(PROJECT_DIR, "bm26_src.zip")
    if REPO_URL:
        run("git", "clone", "--depth", "1", REPO_URL, WORKDIR)
    elif zip_bundle.exists():
        import zipfile

        WORKDIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_bundle) as zf:
            zf.extractall(WORKDIR)
        print(f"Extracted {zip_bundle} -> {WORKDIR}")
    elif Path(PROJECT_DIR, "pyproject.toml").exists():
        # A local copy is much faster than running from Drive.
        ignored = shutil.ignore_patterns(".venv", ".git", "artifacts", "__pycache__", ".*_cache")
        shutil.copytree(PROJECT_DIR, WORKDIR, ignore=ignored)
    else:
        raise FileNotFoundError(
            "Set REPO_URL, or upload bm26_src.zip / project files to PROJECT_DIR."
        )
run("uv", "sync", "--frozen", cwd=WORKDIR)""",
    ),
    (
        "code",
        """#@title Install vLLM (GPU only)
# vLLM pins its own PyTorch build, so it is added to the synced environment afterwards.
# If the installation fails, BM26 scores with Transformers instead, which is slower.
if HAS_GPU:
    try:
        run("uv", "pip", "install", "vllm", "--torch-backend=auto", cwd=WORKDIR)
    except RuntimeError as error:
        print(error, "\\nContinuing with the Transformers backend.")


def bm26(*arguments):
    \"\"\"Run a BM26 command with this notebook's settings.\"\"\"
    options = ["--artifacts-dir", ARTIFACTS, "--teacher-model", TEACHER_MODEL]
    options += ["--niterations", NITERATIONS]
    if MAX_QUERIES > 0:
        options += ["--max-queries", MAX_QUERIES]
    # --no-sync keeps vLLM, which is not part of the lock file.
    run("uv", "run", "--no-sync", "bm26", *options, *arguments, cwd=WORKDIR)""",
    ),
    (
        "code",
        """#@title Phase 0: sanity checks
run("uv", "run", "--no-sync", "pytest", "-q", cwd=WORKDIR)""",
    ),
    (
        "markdown",
        """### Can the search rediscover BM25?

PySR gets labels that BM25 itself produced. Agreement near 1.0 shows that the grouped
Julia loss, the grammar, and the search work here. The first run also installs Julia.""",
    ),
    (
        "code",
        """#@title Phase 0: BM25 rediscovery
script = '''
from bm26.config import PySRConfig
from bm26.evolve import run_bm25_rediscovery

print(run_bm25_rediscovery(PySRConfig(niterations=30, timeout_seconds=300)))
'''
run("uv", "run", "--no-sync", "python", "-c", script, cwd=WORKDIR)""",
    ),
    (
        "markdown",
        """## Phase 2a: audit the teacher

The audit scores a fixed source sample. vLLM returns probabilities, so extreme logits are
clipped, and a clipped logit is only a bound. With a second backend, the audit also checks
that both agree. Each backend runs in its own process, which frees the GPU in between.""",
    ),
    (
        "code",
        """#@title Teacher saturation and backend parity
CHECK_PARITY = True  #@param {type:"boolean"}
if CHECK_PARITY:
    bm26("--teacher-backend", "transformers", "audit", "--pairs", "64")
bm26("audit", "--pairs", "64")""",
    ),
    (
        "markdown",
        """## Phase 2b: score the candidate pools

Teacher logits, lexical features, and Model2Vec cosines (`potion-base-8M`) go to one Parquet
file per split. This is the slow GPU phase, and finished splits are never scored again.
Target pools are scored here as well, but nothing reads them before Phase 5.""",
    ),
    ("code", """bm26("prepare")"""),
    (
        "markdown",
        """## Phase 1: classical baselines

This phase tunes BM25, BM25+, BM25L, QL-Dirichlet, BM25F, DFR-LGD, the burstiness seed
BM26-star, an expert equation, and a linear hybrid. It uses only the source dev splits. It
runs after Phase 2 because the last two baselines rerank the scored pools.""",
    ),
    ("code", """bm26("baselines")"""),
    (
        "markdown",
        """## Phase 3: evolve the equations

| Mode | Kind | Inputs |
|---|---|---|
| `bm26_core` | retrieval | tf, idf, dl_ratio, burst |
| `bm26_term` | retrieval | tf, idf, dl_ratio |
| `bm26_pos` | retrieval | core + tf_pos (one byte per posting) |
| `bm26_pure`, `bm26_plus` | reranking (BM26-D) | lexical features, without or with BM25 |
| `bm26_hybrid` | reranking (BM26-H) | `bm26_plus` + static embedding cosine |

Constants are polished on one half of the source dev queries, and equations are selected on
the other half. Then all systems are locked in `frozen_systems.json`.""",
    ),
    ("code", """bm26("evolve")"""),
    (
        "code",
        """from IPython.display import Image, Markdown, display

display(Image(str(ARTIFACTS / "figures" / "frontier.png"), width=900))""",
    ),
    (
        "markdown",
        """## Phases 4 and 5: learned ceilings and locked zero-shot evaluation

Ridge, pairwise logistic regression, and two LightGBM models are fitted on the same source
queries, teacher targets, and features. All systems then meet the target collections once.""",
    ),
    ("code", """bm26("evaluate")\ndisplay(Markdown((ARTIFACTS / "report.md").read_text()))"""),
    (
        "code",
        """for name in ("forest", "fingerprint_bm26_core", "fingerprint_bm26_term"):
    display(Image(str(ARTIFACTS / "figures" / f"{name}.png"), width=1000))""",
    ),
    (
        "markdown",
        """## Export the winners

Each per-term equation gets a WAND certificate. Certified equations without positional input
are also exported as Python, Java (Lucene), C (SQLite FTS5), and Rust (Tantivy) kernels.""",
    ),
    (
        "code",
        """import json

bm26("export")
systems = json.loads((ARTIFACTS / "frozen_systems.json").read_text())["systems"]
for mode, record in systems["equations"].items():
    print(f"{mode:12s} {record['expression']}")
for path in sorted((ARTIFACTS / "exports" / "bm26_core").iterdir()):
    print(f"\\n===== {path.name} =====\\n{path.read_text()}")""",
    ),
]


def main() -> None:
    """Build, validate, and write the notebook."""
    notebook = new_notebook(
        cells=[
            new_markdown_cell(source, id=f"cell-{i:02d}")
            if kind == "markdown"
            else new_code_cell(source, id=f"cell-{i:02d}")
            for i, (kind, source) in enumerate(CELLS)
        ],
        metadata={
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
    )
    nbformat.validate(notebook)
    nbformat.write(notebook, OUTPUT)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
