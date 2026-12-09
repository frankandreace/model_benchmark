"""Protein variant ranking from deep mutational scans: ProteinGym and BindingGYM.

Each sample is one assay. The model gets the wild-type sequence(s), a short
description of the assay, and N variants (default 50) drawn from the assay
with a fixed seed. It must rank them from highest to lowest measured score.
Score = Spearman's rho between its ranking and the measured DMS scores, so
grading is a computation, not a judge. The benchmark score is the mean rho
over assays (ProteinGym's official leaderboard instead averages by protein,
then by function category; per-assay rho is in the log to recompute that).

  proteingym  217 substitution assays, ProteinGym v1.3 (fitness, stability,
              binding, expression, activity). Higher DMS_score = fitter.
  bindinggym  25 protein-protein binding assays, BindingGYM (Zenodo
              12514160). Higher DMS_score = stronger binding (escape scores
              are already negated upstream).

This follows the setup of PG-LLM (sequence + assay description + 50 variants,
no MSA, no structure), but PG-LLM's exact prompt and variant draw are not
public, so numbers here are comparable across the models you run, not with
the paper's.

Variants are drawn per assay with random.Random(f"{variant_seed}:{assay}"),
so every model sees the same variants. Missing ranks: variants the model
leaves out share the last rank; with no parsable ranking the sample scores 0.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import os
import random
import re
import urllib.request
import zipfile
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Target, mean, scorer, stderr
from inspect_ai.solver import TaskState, generate

CACHE = Path(os.environ.get("HF_HOME", Path.home() / ".cache")) / "variant-ranking"
ITEMS_VERSION = 2  # bump when the prompt fields change, to rebuild the cached samples

PROTEINGYM_ZIP = "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip"
PROTEINGYM_REF = ("https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/"
                  "144fe22b07dfaeec2b366f2346203a9838a55b4c/reference_files/DMS_substitutions.csv")
BINDINGGYM_ZIP = "https://zenodo.org/records/12514160/files/input.zip?download=1"

INSTRUCTIONS = """Rank all {n} variants from the highest to the lowest expected score in this assay.
Reason as much as you need, then end your reply with one line listing every variant number exactly once, highest score first:
RANKING: <number>, <number>, ..."""

PROTEINGYM_PROMPT = """You are an expert in protein biochemistry and deep mutational scanning.

Protein: {molecule_name} ({uniprot}), {organism}
Assay: {assay} ({category}); selection method: {selection_type}; measured phenotype: {phenotype}.
In this dataset a higher score always means a fitter variant (better at what the assay selects for).

Wild-type sequence ({length} residues, numbered from 1):
{sequence}

Variants. Mutations are written <wild-type residue><position><new residue>; multiple mutations are joined by ':'.
{variants}

""" + INSTRUCTIONS

BINDINGGYM_PROMPT = """You are an expert in protein biochemistry, protein-protein interactions and deep mutational scanning.

Assay: {assay}, a deep mutational scan of binding within the complex below (PDB {pdb}).
In this dataset a higher score always means stronger binding between the partners.

Wild-type chains (residues numbered from 1 within each chain; X = residue not resolved in the structure):
{chains}

Variants. Each lists the mutated chain(s) and mutations written <wild-type residue><position><new residue>.
{variants}

""" + INSTRUCTIONS


def _download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.replace(dest)
    return dest


def _draw(rows: list[dict], n: int, seed: str) -> list[dict]:
    rows = [r for r in rows if r["DMS_score"] not in ("", "nan", "NaN", None)]
    rows.sort(key=lambda r: r["mutant"])  # file order must not matter
    return rows if len(rows) <= n else random.Random(seed).sample(rows, n)


def _read_zip_csv(zf: zipfile.ZipFile, name: str, keep: tuple[str, ...] | None = None) -> list[dict]:
    """Rows of a CSV inside the zip, only the `keep` columns (some files are >100 MB)."""
    with zf.open(name) as f:
        rows = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))
        return [r if keep is None else {k: r[k] for k in keep} for r in rows]


def _proteingym_items(n: int, variant_seed: int, singles_only: bool) -> list[dict]:
    cache = CACHE / f"proteingym-v1.3-i{ITEMS_VERSION}-n{n}-s{variant_seed}{'-singles' if singles_only else ''}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    zpath = _download(PROTEINGYM_ZIP, CACHE / "DMS_ProteinGym_substitutions_v1.3.zip")
    ref = _download(PROTEINGYM_REF, CACHE / "DMS_substitutions_v1.3.csv")
    items = []
    with zipfile.ZipFile(zpath) as zf:
        names = {Path(x).name: x for x in zf.namelist()}
        for a in csv.DictReader(open(ref, encoding="utf-8")):
            rows = _read_zip_csv(zf, names[a["DMS_filename"]], ("mutant", "DMS_score"))
            if singles_only:
                rows = [r for r in rows if ":" not in r["mutant"]]
            drawn = _draw(rows, n, f"{variant_seed}:{a['DMS_id']}")
            items.append({
                "id": a["DMS_id"],
                "fields": {
                    "molecule_name": a["molecule_name"], "uniprot": a["UniProt_ID"],
                    "organism": a["source_organism"], "assay": a["selection_assay"] or a["coarse_selection_type"],
                    "category": a["coarse_selection_type"],
                    "selection_type": a["selection_type"], "phenotype": a["raw_DMS_phenotype_name"],
                    "length": len(a["target_seq"]), "sequence": a["target_seq"],
                },
                "category": a["coarse_selection_type"],
                "protein": a["UniProt_ID"],
                "variants": [r["mutant"] for r in drawn],
                "scores": [float(r["DMS_score"]) for r in drawn],
            })
    cache.write_text(json.dumps(items))
    return items


def _chain_mutations(mutant: str) -> str:
    muts = ast.literal_eval(mutant)
    return "; ".join(f"chain {c}: {m.replace(':', ', ')}" for c, m in muts.items() if m)


def _bindinggym_items(n: int, variant_seed: int) -> list[dict]:
    cache = CACHE / f"bindinggym-i{ITEMS_VERSION}-n{n}-s{variant_seed}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    zpath = _download(BINDINGGYM_ZIP, CACHE / "BindingGYM_input.zip")
    items = []
    with zipfile.ZipFile(zpath) as zf:
        for a in _read_zip_csv(zf, "input/BindingGYM.csv"):
            rows = _read_zip_csv(zf, f"input/Binding_substitutions_DMS/{a['DMS_filename']}",
                                 ("mutant", "DMS_score", "wildtype_sequence"))
            drawn = _draw(rows, n, f"{variant_seed}:{a['DMS_id']}")
            chains = ast.literal_eval(rows[0]["wildtype_sequence"])
            del rows
            items.append({
                "id": a["DMS_id"],
                "fields": {
                    "assay": a["DMS_id"], "pdb": Path(a["pdb_file"]).stem,
                    "chains": "\n".join(f"Chain {c} ({len(s)} residues): {s}" for c, s in chains.items()),
                },
                "category": "binding",
                "protein": a["POI"],
                "variants": [_chain_mutations(r["mutant"]) for r in drawn],
                "scores": [float(r["DMS_score"]) for r in drawn],
            })
    cache.write_text(json.dumps(items))
    return items


def _dataset(items: list[dict], template: str, assays: list[str] | None) -> MemoryDataset:
    samples = []
    for it in items:
        if assays and it["id"] not in assays:
            continue
        listing = "\n".join(f"{i}. {v}" for i, v in enumerate(it["variants"], 1))
        samples.append(Sample(
            id=it["id"],
            input=template.format(**it["fields"], variants=listing, n=len(it["variants"])),
            target=json.dumps(it["scores"]),
            metadata={"variants": it["variants"], "category": it["category"], "protein": it["protein"]},
        ))
    return MemoryDataset(samples)


def parse_ranking(text: str, n: int) -> list[int] | None:
    """Variant numbers (1..n) from the last 'RANKING:' line, first mention wins."""
    lines = [ln for ln in text.splitlines() if re.match(r"\W*RANKING\W*:", ln.strip(), re.I)]
    if not lines:
        return None
    seen: list[int] = []
    for tok in re.findall(r"\d+", lines[-1].split(":", 1)[1]):
        k = int(tok)
        if 1 <= k <= n and k not in seen:
            seen.append(k)
    return seen or None


def _ranks(values: list[float]) -> list[float]:
    """Average ranks (1 = smallest), ties share the mean rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = _ranks(a), _ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    return 0.0 if va == 0 or vb == 0 else cov / (va * vb) ** 0.5


def ranking_rho(ranking: list[int] | None, scores: list[float]) -> float:
    """Spearman between the model's ranking (best first) and the measured scores."""
    n = len(scores)
    if not ranking:
        return 0.0
    predicted = [0.0] * n  # higher = model thinks higher score; unranked share the bottom
    for pos, k in enumerate(ranking):
        predicted[k - 1] = float(n - pos)
    return spearman(predicted, scores)


@scorer(metrics=[mean(), stderr()])
def spearman_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        scores = json.loads(target.text)
        ranking = parse_ranking(state.output.completion, len(scores))
        rho = ranking_rho(ranking, scores)
        return Score(
            value=rho,
            answer=", ".join(map(str, ranking or [])),
            explanation=(f"Spearman rho {rho:.3f}; ranked {len(ranking or [])}/{len(scores)} variants"
                         if ranking else "no RANKING line found: rho counted as 0"),
            metadata={"ranked": len(ranking or []), "n": len(scores), "parsed": ranking is not None},
        )

    return score


@task
def proteingym(n_variants: int = 50, variant_seed: int = 0, singles_only: bool = False,
               assays: list[str] | None = None) -> Task:
    items = _proteingym_items(n_variants, variant_seed, singles_only)
    return Task(dataset=_dataset(items, PROTEINGYM_PROMPT, assays),
                solver=generate(), scorer=spearman_scorer(), version="1.3")


@task
def bindinggym(n_variants: int = 50, variant_seed: int = 0, assays: list[str] | None = None) -> Task:
    items = _bindinggym_items(n_variants, variant_seed)
    return Task(dataset=_dataset(items, BINDINGGYM_PROMPT, assays),
                solver=generate(), scorer=spearman_scorer())
