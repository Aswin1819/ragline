# Customer brief: adopting Ragline at a mid-size asset manager

*A realistic adoption scenario, written the way a forward-deployed engineer
would brief the team before week one. The company is fictional; the problems
are the ones every enterprise RAG rollout hits.*

## The customer

**Northgate Capital** (fictional), ~1,200 staff. The **Investment Research
Platform** team (6 engineers, 1 PM) owns internal search. Analysts and
compliance officers ask questions over ~40,000 documents: 10-K/10-Q filings
(PDFs, dense tables), broker research (PDF), internal wiki (Confluence export,
HTML), and policy manuals (DOCX). A pilot "chat with filings" bot shipped six
months ago on a LangChain notebook-turned-service.

## Persona

**Priya, staff engineer and tech lead of the platform team.** She inherited the
pilot. She is not an ML researcher; she is accountable for uptime, cost and
"why did the bot say that" escalations from compliance. Her manager wants the
bot extended from filings to the wiki and policies this quarter.

## Pain (in her words)

1. *"Every night we re-embed all 40k documents because we can't tell what
   changed. That's 3 hours of GPU and it blocks the morning refresh when it
   fails halfway."*
2. *"When someone changes the chunk size, we have no idea if retrieval got
   better or worse. We find out from angry analysts."*
3. *"Compliance asked why the bot cited a superseded policy. It took two days
   to reconstruct what the retriever returned and why."*
4. *"Tables in 10-Ks come out as word soup. Questions about segment revenue
   are basically a coin flip."*
5. *"Deleted documents keep showing up in answers for a week."*

## What Ragline gives her (mapped to the pain)

| Pain | Ragline capability | How we prove it in the pilot |
|---|---|---|
| Full nightly re-embed | content-hash incremental ingest + chunk embedding cache | ingest report: `unchanged` vs `chunks_embedded` per run; nightly embed time |
| Half-failed refreshes | staging version + atomic swap + `--resume` | kill the job mid-run in a drill; queries keep serving; resume finishes |
| "Did it get better?" | `ragline eval` on their labelled queries + `bench` grid + CI gate | gate blocks a PR that drops recall@10 by >3 points |
| "Why this answer?" | inspection UI (chunks, per-stage scores, side-by-side configs) + OTel traces | compliance reconstructs an answer from a trace id in < 10 minutes |
| Tables as word soup | pdfplumber tables → markdown blocks; structure-aware chunker keeps tables whole | FinanceBench page-level recall, structure vs recursive chunking |
| Right page, wrong company | `context: "{name}"` puts the document name at the top of every chunk | FinanceBench nDCG@10 0.394 → 0.424 (`bench/results/financebench-pages.md`) |
| Ghost deletes | deletes propagate on the next ingest (doc missing from listing = gone) | delete drill: doc absent from results immediately after swap |
| Superseded answers | metadata filters (`{"status": "current"}`), abstention when evidence is weak | abstention rate and unsupported-claim rate on a red-team set |

## Success metrics (agreed before starting)

- **Retrieval quality:** recall@10 ≥ 0.85 and nDCG@10 +0.05 over the current
  pilot on 200 analyst-labelled questions (labelled in week 1, frozen).
- **Freshness:** nightly ingest of a typical day's changes (~300 docs) in < 10
  minutes, versus ~3 hours today.
- **Trust:** ≥ 95% of answer sentences carry a valid citation; faithfulness
  ≥ 0.9 (Claude-as-judge, spot-checked by compliance on 50 answers);
  "I don't know" instead of an unsupported answer on the red-team set.
- **Cost:** ≤ $0.01 per answered question at expected volume (~2k/day).
- **Operability:** zero partially-built indexes served; rollback < 1 minute.

## Scope (6 weeks)

- In: filings + wiki + policies; local folder (file share mirror) and the
  Confluence REST API via the `rest` connector; pgvector on their existing
  Postgres 16; the CI quality gate; inspection UI behind their SSO proxy.
- **Scope cuts (explicitly out):**
  - No end-user chat UI - the existing analyst front end calls `/api/answer`.
  - No fine-tuned embeddings - start with off-the-shelf; revisit only if the
    eval shows a domain gap.
  - No document-level ACLs in v1 - the corpus is readable by all analysts;
    ACL-aware filtering is designed (metadata filters) but not built.
  - No streaming answers, no multi-turn memory.
  - OCR only for the ~2% of scanned broker PDFs; no handwriting.

## Risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Labelled eval set is too small or biased toward easy questions | high | stratify by doc type and question type; include table and multi-hop questions; freeze before tuning |
| Broker PDFs with complex layouts (multi-column, rotated tables) | medium | measure per-doc-type recall; route bad layouts to OCR or a layout model later |
| pgvector HNSW recall drops at 1M+ chunks | low (40k docs ≈ 400k chunks) | benchmark exact vs HNSW recall on their data; tune `ef_search` |
| LLM judge disagrees with compliance | medium | calibrate the judge on 50 human-labelled answers before trusting its numbers |
| Data residency / retention constraints on LLM calls | medium | confirm the provider's retention terms with legal before go-live; retrieval works without any LLM |
| Team can't maintain it after handover | medium | everything is config + small interfaces; LEARNING.md exercises run as onboarding |

## Week-one plan

1. Mirror 1,000 representative docs; run `ragline ingest` locally; open the UI with Priya.
2. Workshop with 3 analysts to write 200 questions with relevant doc ids/pages.
3. `ragline eval` baseline for dense / BM25 / hybrid / hybrid+rerank; pick the
   default from numbers, not opinions.
4. Wire the CI gate on the frozen set; set thresholds 2 points under baseline.
