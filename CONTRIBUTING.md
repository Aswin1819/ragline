# Contributing to Ragline

Thanks for helping. Ragline is small on purpose: every stage is one interface
in `src/ragline/interfaces.py` and a handful of registered implementations.

## Dev setup

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional, for local models
pip install -e ".[dev,local,claude]"
pre-commit install             # ruff, ruff-format, mypy, ESLint, Prettier on every commit
pytest -q                      # offline, fakes only, ~seconds
pytest -q -m pg                # needs docker compose up db  (RAGLINE_PG_DSN)
pytest -q -m slow              # downloads models / data
```

## Web UI

The inspector lives in `src/ragline/web/static/` (plain ES modules, no bundler).
Styles are Tailwind, built from `web/src/input.css`; the compiled `app.css` is
committed so `pip install` users never need Node.

```bash
cd web && npm ci
npm run watch                  # rebuild app.css while you edit
npm run lint && npm run format:check
npm run screenshots            # refresh docs/images/ (needs `ragline serve` and `ragline ui`)
```

Check every screen in light and dark, at desktop and phone widths. Use the
design tokens (`bg-card`, `text-muted-foreground`, `badge-success`, ...), not
raw colours, so both themes keep WCAG AA contrast.

## Adding a component

1. Implement the interface (e.g. `Chunker.chunk(doc) -> list[Chunk]`).
2. Decorate it: `@register("chunker", "my-chunker")`.
3. Make sure its module is imported by the package `__init__` (built-ins) or
   expose it through the `ragline.plugins` entry-point group (third-party).
4. Add an offline test. Chunkers must be **deterministic** - incremental
   indexing assumes the same input yields the same chunks.
5. If it changes retrieval quality, run `ragline bench bench/configs/ci.yaml`
   and include the before/after table in the PR.

## Rules of the road

- Unit tests never touch the network or download models: use the `fake`
  embedder / reranker / LLM.
- Secrets are only ever read from the environment; configs name the
  variable, never the value.
- Benchmark claims in docs must come from a results JSON in `bench/results/`.
- `ruff check .`, `ruff format --check .` and `mypy` must pass (pre-commit runs them).
