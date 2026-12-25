"""Shared fixtures: everything offline (fake embedder / reranker / LLM, local store)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragline.config import Component, PipelineConfig

DOCS = {
    "solar.md": "# Solar power\n\nSolar panels convert sunlight into electricity using photovoltaic cells. "
    "Panel efficiency is typically between 15 and 22 percent.\n\n## Storage\n\n"
    "Batteries store excess solar energy for use at night.",
    "wind.md": "# Wind power\n\nWind turbines convert the kinetic energy of moving air into electricity. "
    "Offshore wind farms have stronger and steadier winds than onshore sites.",
    "coffee.txt": "Espresso is brewed by forcing hot water through finely ground coffee beans at high pressure. "
    "A typical shot takes 25 to 30 seconds.",
}


def write_docs(root: Path, docs: dict[str, str] = DOCS) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name, text in docs.items():
        (root / name).write_text(text, encoding="utf-8")
    return root


def offline_config(tmp_path: Path, docs_dir: Path, **over) -> PipelineConfig:
    data = dict(
        name="test",
        state_dir=str(tmp_path / "state"),
        sources=[Component(type="local", path=str(docs_dir))],
        chunker=Component(type="recursive", chunk_size=200, chunk_overlap=20),
        embedder=Component(type="fake", dim=128),
        store=Component(type="local"),
        generation={"llm": {"type": "fake"}, "max_contexts": 3},
        rerank={"enabled": False, "type": "fake"},
        runtime={"batch_size": 2, "concurrency": 2, "trace": "file"},
    )
    data.update(over)
    return PipelineConfig.model_validate(data)


@pytest.fixture
def docs_dir(tmp_path: Path) -> Path:
    return write_docs(tmp_path / "docs")


@pytest.fixture
def pipeline(tmp_path: Path, docs_dir: Path):
    from ragline.runtime.pipeline import Pipeline

    p = Pipeline(offline_config(tmp_path, docs_dir))
    yield p
    p.close()
