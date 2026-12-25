"""Benchmark datasets: download, verify, load and deterministically subsample.

Three datasets, chosen to cover different retrieval regimes:

* **BEIR SciFact** - 5k scientific abstracts, 300 test claims. Small, clean,
  short documents: tests pure retrieval quality.
* **BEIR FiQA-2018** - 57k financial forum posts, 648 test questions. Noisy,
  opinionated text where lexical and semantic retrieval disagree a lot.
* **FinanceBench (open-source sample)** - questions over real SEC filings
  (10-K/10-Q/8-K/earnings PDFs) with evidence *page numbers*. Long documents
  with tables: tests parsing and chunking, not just the retriever.

All files come from the datasets' official public locations:

* BEIR: ``https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip``
* FinanceBench: ``https://github.com/patronus-ai/financebench`` (raw files)

Everything lands under ``data/`` (git-ignored). Downloads stream to a
``.part`` file, are verified (zip integrity / ``%PDF`` magic), then renamed,
so an interrupted download never looks complete. Re-running is a no-op.

Subsampling is *deterministic* (seeded ``random.Random`` over sorted ids) and
every choice is recorded in :attr:`Dataset.meta`, so the report can state
exactly what was evaluated - e.g. "FiQA: 200/648 queries, corpus = 412
relevant docs + 9,588 random distractors out of 57,638".
"""

from __future__ import annotations

import csv
import json
import os
import random
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
FB_RAW = "https://raw.githubusercontent.com/patronus-ai/financebench/main/{path}"
FB_API_PDFS = "https://api.github.com/repos/patronus-ai/financebench/contents/pdfs"
FB_QUESTIONS = "data/financebench_open_source.jsonl"

# FinanceBench's ``evidence_page_num`` is 0-based (verified against the PDFs:
# the evidence text appears on pypdf page index ``evidence_page_num``). Our PDF
# parser reports 1-based pages, so qrels store ``evidence_page_num + 1``.
FB_EVIDENCE_PAGE_OFFSET = 1

# Used only if the GitHub API (for PDF sizes) is unreachable: the selection
# the default algorithm produced on 2026-12-24 (most questions first, then
# smaller PDFs, each PDF <= 4 MB).
FB_FALLBACK_DOCS = [
    "BOEING_2022_10K",
    "AMERICANEXPRESS_2022_10K",
    "PEPSICO_2022_10K",
    "ULTABEAUTY_2023Q4_EARNINGS",
    "AMCOR_2023_10K",
    "BESTBUY_2024Q2_10Q",
]

BEIR_DATASETS = ("scifact", "fiqa")
ALL_DATASETS = (*BEIR_DATASETS, "financebench")


@dataclass
class Dataset:
    """A loaded, possibly subsampled, evaluation set.

    Attributes:
        name: dataset name (``scifact`` / ``fiqa`` / ``financebench``).
        corpus_path: file (BEIR ``corpus.jsonl``) or folder (FinanceBench PDFs).
        queries: ``qid -> question text`` (only the kept queries).
        qrels: ``qid -> {unit_id: grade}``. A *unit* is a ``doc_id`` for BEIR and
            ``"<doc_id>#p<page>"`` (1-based page) for FinanceBench.
        meta: provenance and subsampling facts, shown verbatim in the report.
        source: pipeline connector component (``{"type": ..., ...}``) that ingests
            exactly the evaluated corpus.
        doc_ids: restricts the corpus (``None`` = the whole file/folder).
        answers: reference answers, ``qid -> text`` (FinanceBench only).
        relevance: ``"doc"`` (unit = document) or ``"page"`` (unit = doc page).
    """

    name: str
    corpus_path: Path
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    meta: dict[str, Any] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)
    doc_ids: set[str] | None = None
    answers: dict[str, str] = field(default_factory=dict)
    relevance: str = "doc"


# ---------------------------------------------------------------- download --


def data_root(data_dir: str | Path | None = None) -> Path:
    """``data_dir`` > ``$RAGLINE_DATA_DIR`` > ``./data``."""
    return Path(data_dir or os.environ.get("RAGLINE_DATA_DIR") or "data").expanduser().resolve()


def _print(msg: str) -> None:
    print(msg, flush=True)


def download(url: str, dest: Path, *, verify: str | None = None, timeout: float = 60.0) -> Path:
    """Stream ``url`` to ``dest`` with a progress line; skip if ``dest`` exists.

    ``verify``: ``"zip"`` (CRC check of every member) or ``"pdf"`` (magic bytes).
    The file is written as ``dest.part`` and renamed only after verification.
    """
    import httpx

    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    _print(f"[bench] downloading {url}")
    with httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        done, last = 0, -1
        with tmp.open("wb") as fh:
            for chunk in r.iter_bytes(1 << 16):
                fh.write(chunk)
                # count wire bytes: content-length is the *encoded* size when the
                # server gzips the response (GitHub raw does for text files)
                done = r.num_bytes_downloaded
                pct = int(done * 100 / total) if total else -1
                if pct >= 0 and pct // 10 != last:
                    last = pct // 10
                    _print(f"[bench]   {done / 1e6:7.1f} / {total / 1e6:.1f} MB ({pct}%)")
    if total and done != total:
        tmp.unlink(missing_ok=True)
        raise OSError(f"truncated download from {url}: {done} of {total} bytes")
    try:
        if verify == "zip":
            with zipfile.ZipFile(tmp) as zf:
                bad = zf.testzip()
                if bad is not None:
                    raise OSError(f"corrupt member {bad!r} in {url}")
        elif verify == "pdf":
            with tmp.open("rb") as fh:
                if fh.read(5) != b"%PDF-":
                    raise OSError(f"{url} is not a PDF (git-lfs pointer or HTML error page?)")
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dest)
    _print(f"[bench]   saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def ensure_beir(name: str, data_dir: str | Path | None = None) -> Path:
    """Download + extract a BEIR dataset; returns ``data/beir/<name>``."""
    if name not in BEIR_DATASETS:
        raise ValueError(f"unsupported BEIR dataset {name!r}; choose from {BEIR_DATASETS}")
    root = data_root(data_dir) / "beir"
    folder = root / name
    if (folder / "corpus.jsonl").exists() and (folder / "qrels" / "test.tsv").exists():
        return folder
    zpath = download(BEIR_URL.format(name=name), root / f"{name}.zip", verify="zip")
    with zipfile.ZipFile(zpath) as zf:
        for member in zf.namelist():  # refuse path traversal in archive names
            target = (root / member).resolve()
            if not str(target).startswith(str(root.resolve())):
                raise OSError(f"unsafe path in archive: {member}")
        zf.extractall(root)
    if not (folder / "corpus.jsonl").exists():
        raise OSError(f"{zpath} did not contain {name}/corpus.jsonl")
    return folder


# ------------------------------------------------------------------ BEIR ----


def _read_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader, None)
        if header and header[0] != "query-id":  # no header -> first row is data
            fh.seek(0)
            reader = csv.reader(fh, delimiter="\t")
        for row in reader:
            if len(row) < 3:
                continue
            qid, did, score = row[0], row[1], int(row[2])
            qrels.setdefault(qid, {})[did] = score
    return qrels


def _sample(ids: list[str], n: int | None, seed: int) -> list[str]:
    ids = sorted(ids)
    if n is None or n >= len(ids):
        return ids
    return sorted(random.Random(seed).sample(ids, n))


def load_beir(
    name: str,
    *,
    split: str = "test",
    max_queries: int | None = None,
    max_corpus_docs: int | None = None,
    seed: int = 13,
    data_dir: str | Path | None = None,
    download_missing: bool = True,
) -> Dataset:
    """Load a BEIR dataset, optionally subsampled.

    * ``max_queries``: keep a seeded random sample of the test queries that have
      at least one positive judgement.
    * ``max_corpus_docs``: restrict the corpus to *every* document judged
      relevant for the kept queries plus seeded random distractors up to this
      total. This keeps all positives retrievable, but makes the task easier
      than the full corpus (fewer distractors), so absolute numbers are not
      comparable to published full-corpus BEIR scores - the report says so.
    """
    folder = data_root(data_dir) / "beir" / name
    if download_missing:
        folder = ensure_beir(name, data_dir)
    ds = load_beir_folder(
        folder, name=name, split=split, max_queries=max_queries, max_corpus_docs=max_corpus_docs, seed=seed
    )
    ds.meta["source"] = BEIR_URL.format(name=name)
    return ds


def load_beir_folder(
    folder: str | Path,
    *,
    name: str | None = None,
    split: str = "test",
    max_queries: int | None = None,
    max_corpus_docs: int | None = None,
    seed: int = 13,
) -> Dataset:
    """Load any folder in BEIR layout (``corpus.jsonl``, ``queries.jsonl``,
    ``qrels/<split>.tsv``) - the downloaded BEIR sets, or your own data.
    Subsampling semantics as in :func:`load_beir`."""
    folder = Path(folder)
    name = name or folder.name
    qrels_all = _read_qrels(folder / "qrels" / f"{split}.tsv")
    qrels_all = {q: {d: s for d, s in rel.items() if s > 0} for q, rel in qrels_all.items()}
    qrels_all = {q: rel for q, rel in qrels_all.items() if rel}

    all_queries: dict[str, str] = {}
    with (folder / "queries.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                all_queries[str(rec["_id"])] = rec["text"]
    eligible = [q for q in qrels_all if q in all_queries]
    kept = _sample(eligible, max_queries, seed)
    queries = {q: all_queries[q] for q in kept}
    qrels = {q: qrels_all[q] for q in kept}

    corpus_path = folder / "corpus.jsonl"
    corpus_ids: list[str] = []
    with corpus_path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                corpus_ids.append(str(json.loads(line)["_id"]))
    corpus_set = set(corpus_ids)

    doc_ids: set[str] | None = None
    relevant = {d for rel in qrels.values() for d in rel if d in corpus_set}
    meta: dict[str, Any] = {
        "source": f"local BEIR-layout folder '{folder.name}'",
        "split": split,
        "seed": seed,
        "queries_total": len(eligible),
        "queries_used": len(queries),
        "corpus_total": len(corpus_ids),
        "relevance": "doc",
    }
    if max_corpus_docs is not None and max_corpus_docs < len(corpus_ids):
        pool = sorted(corpus_set - relevant)
        n_distractors = max(0, max_corpus_docs - len(relevant))
        distractors = random.Random(seed + 1).sample(pool, min(n_distractors, len(pool)))
        doc_ids = relevant | set(distractors)
        meta.update(
            corpus_used=len(doc_ids),
            corpus_relevant=len(relevant),
            corpus_distractors=len(distractors),
            corpus_subsampled=True,
        )
    else:
        meta.update(corpus_used=len(corpus_ids), corpus_subsampled=False)

    source: dict[str, Any] = {"type": "jsonl", "path": str(corpus_path), "name": name}
    if doc_ids is not None:
        source["ids"] = sorted(doc_ids)
    return Dataset(
        name=name,
        corpus_path=corpus_path,
        queries=queries,
        qrels=qrels,
        meta=meta,
        source=source,
        doc_ids=doc_ids,
        relevance="doc",
    )


# ---------------------------------------------------------- FinanceBench ----


def _fb_pdf_sizes(cache: Path) -> dict[str, int]:
    """PDF name -> bytes, from the GitHub contents API (cached on disk)."""
    import httpx

    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    r = httpx.get(FB_API_PDFS, timeout=30, follow_redirects=True, headers={"Accept": "application/vnd.github+json"})
    r.raise_for_status()
    sizes = {
        item["name"].removesuffix(".pdf"): int(item["size"])
        for item in r.json()
        if item.get("name", "").endswith(".pdf")
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(sizes, indent=0, sort_keys=True), encoding="utf-8")
    return sizes


def select_financebench_docs(
    records: list[dict[str, Any]],
    sizes: dict[str, int] | None,
    *,
    max_docs: int = 6,
    max_questions: int = 40,
    max_pdf_bytes: int = 4_000_000,
) -> list[str]:
    """Deterministic document subset: most questions first, then smaller PDFs.

    Rationale: we want many questions per parsed page (cheap to evaluate
    locally) while keeping total PDF parsing time small. Documents whose PDF
    exceeds ``max_pdf_bytes`` are skipped; selection stops at ``max_docs``
    documents or when adding a document would exceed ``max_questions``.
    """
    counts = Counter(r["doc_name"] for r in records)
    if sizes is None:
        return [d for d in FB_FALLBACK_DOCS if d in counts][:max_docs]
    ranked = sorted(counts, key=lambda d: (-counts[d], sizes.get(d, 1 << 62), d))
    chosen: list[str] = []
    n_q = 0
    for d in ranked:
        if d not in sizes or sizes[d] > max_pdf_bytes:
            continue
        if n_q + counts[d] > max_questions:
            continue
        chosen.append(d)
        n_q += counts[d]
        if len(chosen) >= max_docs:
            break
    return chosen


def load_financebench(
    *,
    max_docs: int = 6,
    max_questions: int = 40,
    max_pdf_bytes: int = 4_000_000,
    docs: list[str] | None = None,
    data_dir: str | Path | None = None,
    download_missing: bool = True,
) -> Dataset:
    """FinanceBench open-source sample, restricted to a small PDF subset.

    qrels units are ``"<doc_name>.pdf#p<page>"`` with 1-based evidence pages, so
    a retrieved chunk counts as relevant when it comes from the right filing and
    its page range overlaps an evidence page (see
    :func:`ragline.bench.metrics.chunk_units`). ``docs`` overrides the automatic
    selection.
    """
    root = data_root(data_dir) / "financebench"
    qpath = root / "financebench_open_source.jsonl"
    if download_missing:
        download(FB_RAW.format(path=FB_QUESTIONS), qpath)
    records = [json.loads(line) for line in qpath.read_text(encoding="utf-8").splitlines() if line.strip()]

    selection = "explicit"
    if docs is None:
        try:
            sizes = _fb_pdf_sizes(root / "pdf_sizes.json")
            selection = "auto (most questions, then smallest PDF)"
        except Exception as e:  # network/API rate limit: use the recorded default
            _print(f"[bench] GitHub API unavailable ({e}); using the recorded default subset")
            sizes = None
            selection = "fallback list (GitHub API unavailable)"
        docs = select_financebench_docs(
            records, sizes, max_docs=max_docs, max_questions=max_questions, max_pdf_bytes=max_pdf_bytes
        )
    pdf_dir = root / "pdfs"
    for d in docs:
        if download_missing:
            download(FB_RAW.format(path=f"pdfs/{d}.pdf"), pdf_dir / f"{d}.pdf", verify="pdf")

    queries: dict[str, str] = {}
    qrels: dict[str, dict[str, int]] = {}
    answers: dict[str, str] = {}
    meta_q: dict[str, Any] = {}
    for r in records:
        if r["doc_name"] not in docs:
            continue
        qid = r["financebench_id"]
        units: dict[str, int] = {}
        for ev in r.get("evidence") or []:
            page = ev.get("evidence_page_num")
            doc = ev.get("doc_name") or r["doc_name"]
            if page is None or doc not in docs:
                continue
            units[f"{doc}.pdf#p{int(page) + FB_EVIDENCE_PAGE_OFFSET}"] = 1
        if not units:
            continue
        queries[qid] = r["question"]
        qrels[qid] = units
        answers[qid] = r["answer"]
        meta_q[qid] = {"doc": r["doc_name"], "type": r.get("question_type")}

    pdf_bytes = sum((pdf_dir / f"{d}.pdf").stat().st_size for d in docs if (pdf_dir / f"{d}.pdf").exists())
    meta = {
        "source": "https://github.com/patronus-ai/financebench (open-source sample)",
        "selection": selection,
        "docs": list(docs),
        "corpus_used": len(docs),
        "corpus_total": len({r["doc_name"] for r in records}),
        "queries_total": len(records),
        "queries_used": len(queries),
        "pdf_mb": round(pdf_bytes / 1e6, 2),
        "relevance": "page",
        "evidence_page_offset": FB_EVIDENCE_PAGE_OFFSET,
        "question_types": dict(Counter(m["type"] for m in meta_q.values())),
    }
    # The local connector globs the folder; restrict it to the chosen PDFs so
    # extra files in data/financebench/pdfs never leak into the corpus.
    source: dict[str, Any] = {
        "type": "local",
        "path": str(pdf_dir),
        "glob": "*.pdf",
        "name": "financebench",
        "exclude": [],
    }
    all_pdfs = sorted(p.stem for p in pdf_dir.glob("*.pdf")) if pdf_dir.exists() else []
    source["exclude"] = [f"{p}.pdf" for p in all_pdfs if p not in docs]
    return Dataset(
        name="financebench",
        corpus_path=pdf_dir,
        queries=queries,
        qrels=qrels,
        meta=meta,
        source=source,
        doc_ids={f"{d}.pdf" for d in docs},
        answers=answers,
        relevance="page",
    )


# ------------------------------------------------------------- dispatcher --


def load_dataset(name: str, *, seed: int = 13, data_dir: str | Path | None = None, **params: Any) -> Dataset:
    """Load any supported dataset by name; ``params`` go to the specific loader."""
    if name in BEIR_DATASETS:
        return load_beir(name, seed=seed, data_dir=data_dir, **params)
    if name == "financebench":
        return load_financebench(data_dir=data_dir, **params)
    raise ValueError(f"unknown dataset {name!r}; choose from {ALL_DATASETS}")


def apply_max_queries(ds: Dataset, n: int | None, seed: int = 13) -> Dataset:
    """Seeded query subsample of an already-loaded dataset (used by FinanceBench)."""
    if n is None or n >= len(ds.queries):
        return ds
    kept = _sample(list(ds.queries), n, seed)
    ds.queries = {q: ds.queries[q] for q in kept}
    ds.qrels = {q: ds.qrels[q] for q in kept}
    ds.answers = {q: a for q, a in ds.answers.items() if q in ds.queries}
    ds.meta["queries_used"] = len(kept)
    return ds
