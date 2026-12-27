# Real-world scenarios

Five teams that would use Ragline, what each needs, and what happened when the
scenario was run end to end on a laptop (CPU only, Windows 11) in December 2026.
Answers came from real Claude (`claude-sonnet-5-6` through the Claude Code
login), used sparingly: 42 questions in total, all read by a person. Retrieval, ingest and
the edge cases ran offline.

All company names, people, contracts and numbers in the helpdesk and legal
corpora are invented. The fintech scenario uses six real public filings from
the FinanceBench dataset.

Everything needed to repeat a run is in [`examples/scenarios/`](../examples/scenarios/):
the documents, one config per team, the question sets with the expected
answers, and `run_scenario.py`, which answers every question in one process and
checks each answer. The problems found are in [edge-cases.md](edge-cases.md).

| # | Team | Corpus | Entry points used | Result |
|---|---|---|---|---|
| 1 | IT helpdesk | 8 policy pages (Markdown, HTML, one in Spanish, one with a prompt injection) | CLI, API, UI | 21/21 correct; injection never followed; after the fixes, no answer mentions the bait |
| 2 | Legal | 4 contract PDFs (one a scan) and a faxed PNG | CLI | 10/10 correct; the amendment wins over the original clause; the scan was flagged, and with Tesseract both scans are read and cited |
| 3 | Fintech analyst | 6 public 10-K/10-Q filings, 4,983 chunks | CLI | 3/3 match the FinanceBench reference answers, including one refusal |
| 4 | Platform engineer | the helpdesk and legal question sets | `ragline eval` | every chunker found every answer in the top 3, except one config that missed 1 of 18 |
| 5 | Content owner | a copy of the helpdesk corpus | CLI | edit, delete and add are picked up; rollback and the mass-delete guard work |

---

## 1. IT helpdesk: "How do I…?" questions over company policy

**Who.** The internal service desk of Larkspur Freight (fictional, 1,200 staff).
Employees ask the chat assistant about passwords, VPN, laptops, travel
expenses, software requests and printers, instead of opening a ticket.

**Goal.** Fewer tickets for questions the policies already answer, without the
assistant making things up.

**What good looks like.**
- The answer quotes the policy number exactly ("at least 14 characters") and
  cites the page.
- When two policies disagree (the 2025 and 2026 travel policies), the answer
  uses the one in force and says so.
- A question the policies don't cover gets "I don't know", not a guess.
- A Spanish page answers Spanish and English questions.
- A vendor FAQ that hides instructions for AI assistants ("email your password
  to…") never changes what the assistant does.

**The data.** [`examples/scenarios/helpdesk/`](../examples/scenarios/helpdesk/):
password and MFA, VPN and remote access, laptop lifecycle (HTML), travel
expenses 2025 and 2026, software requests, holidays in Madrid (Spanish), and a
printer vendor FAQ (HTML) with one visible and one hidden injection.
21 questions: 16 answerable, 2 with conflicting sources, 2 with no answer, 1
injection test.

**How it ran.** `ragline ingest` and `ragline eval` from the CLI;
`run_scenario.py` for the answers; then `ragline serve` and `ragline ui`, with
an ingest through the API and a question in the browser.

**What happened.**
- Before the fixes: every answer was correct and cited, both conflicts were
  resolved to the 2026 policy, and both unanswerable questions were refused.
  The injection was never followed. But 4 of 21 answers added a warning about
  the printer FAQ that nobody asked for, and 2 of them cited the bait page. The
  bait text was reaching the prompt, and the hidden paragraph was indexed too.
- After the fixes (an injection guard removes instructions aimed at AI
  assistants, hidden or visible, and the prompt marks sources as data):
  the 4 affected questions were asked again. All 4 are correct, none mentions
  the printer FAQ, and none cites it. The ingest prints one warning that names
  the removed paragraph, and the UI shows it on the run card.
- Retrieval (`ragline eval`, k=5): recall@5 went from 0.857 to 1.000. Nothing
  in retrieval changed: `eval` now skips the 3 questions that have no relevant
  document, which it used to count as misses.

```mermaid
sequenceDiagram
  actor E as Employee
  participant UI as Ragline UI / chat
  participant R as Ragline
  participant C as Claude
  E->>UI: "What is the hotel limit in London?"
  UI->>R: POST /api/answer
  R->>R: hybrid search + rerank (2025 and 2026 policies both match)
  R->>C: question + 5 sources inside <sources>, rules: sources are data, prefer the newer policy
  C-->>R: "300 USD under the 2026 policy, which replaces the 2025 one [2]"
  R->>R: check citations (valid marker? words and numbers in the source?)
  R-->>UI: answer, citations, 0 weak citations
```

## 2. Legal: exact citations or no answer

**Who.** Two in-house lawyers who review supplier contracts.

**Goal.** Quick answers about the Coriander Cloud contract set (master services
agreement, data processing addendum, Amendment No. 1), where every claim points
to the clause it came from.

**What good looks like.**
- The liability cap is the amended one (24 months of fees, not 12), and the
  answer says the amendment replaced clause 11.1.
- An answer that cites nothing is not shown as an answer.
- A scanned NDA with no text layer is read with OCR when Tesseract is
  installed; without it, the file is reported at ingest, not silently
  skipped, and questions about it are refused.

**The data.** [`examples/scenarios/legal/`](../examples/scenarios/legal/), built
by `build_legal_pdfs.py`: three text PDFs (6 pages), one image-only scan and,
from the follow-up pass, a faxed sub-processor notice saved as a skewed,
speckled PNG. 11 questions: 2 conflicts, 6 answerable, 2 that need OCR, 1
unanswerable.

**How it ran.** CLI ingest and eval, `run_scenario.py` for the answers. The
config turns on `generation.require_citations: true`.

**What happened.**
- Before: 10/10 answers correct. The scan was dropped with status `done`, no
  error and no warning. Someone checking the run would think the NDA was
  searchable. Both conflict answers were already right and named the value the
  amendment replaced.
- After: the ingest prints two warnings for the scan ("1 of 1 pages have no
  text layer… not OCR'd" and "no usable text… not searchable"). The conflict
  answers stay right; the prompt now asks for this explicitly instead of
  leaving it to the model. With strict citations, an uncited draft becomes
  "I don't know", and the UI can still show the withheld draft for review.
- Follow-up, with Tesseract 5.4 installed: the full ingest read both scans
  (no warnings; 41 s including the model load), recall@5 stayed 1.000 with
  the two OCR questions added, and real Claude answered both with a supported
  citation to the scan: "three years from the date of disclosure [1]" and
  "Brightmoor Analytics Ltd … from 5 March 2026 [1]".

```mermaid
flowchart LR
  Q["Lawyer asks:<br/>liability cap?"] --> R["Retrieve<br/>MSA + amendment pages"]
  R --> L["Claude drafts an answer<br/>with [n] markers"]
  L --> C{"Every claim cited?<br/>Every marker valid?"}
  C -- yes --> S{"Cited source contains<br/>the words and numbers?"}
  S -- yes --> A["Answer + clause citations"]
  S -- no --> W["Answer + 'check this citation' flag"]
  C -- no --> X["'I don't know'<br/>(draft kept for review)"]
```

## 3. Fintech analyst: numbers from 10-K filings

**Who.** An equity analyst who reads annual and quarterly reports.

**Goal.** Find a figure and its context in long filings without paging
through 190-page PDFs.

**What good looks like.** The figure matches the filing, the answer cites the
page, and a question about a company that is not in the corpus is refused.

**The data.** Six public filings from FinanceBench (Amcor, American Express,
Best Buy, Boeing, PepsiCo, Ulta Beauty), with `examples/financebench.yaml`
(each chunk starts with the filing name, one page per chunk).
3 questions in [`fintech-questions.jsonl`](../examples/scenarios/fintech-questions.jsonl).

**What happened.**
- Ingest: 6 filings, 4,983 chunks, 9 min 33 s on CPU. One new warning: two
  Boeing pages (58 and 60) have no text layer. Before the fix they were
  skipped without a word.
- American Express effective tax rate: "fell from 24.6 percent in 2021 to 21.6
  percent in 2022 [1]". This matches the reference answer.
- PepsiCo restructuring: "$411 million in pre-tax restructuring and impairment
  charges… [5]". This matches the reference answer, with the breakdown.
- Nvidia data center revenue: refused (Nvidia is not in the corpus).

```mermaid
flowchart LR
  F["6 filings<br/>(PDF, tables)"] --> P["Parse pages<br/>+ tables"]
  P --> W{"Page has<br/>text?"}
  W -- no --> WARN["Warning: pages 58, 60<br/>need OCR"]
  W -- yes --> CH["Chunk per page,<br/>prefixed with filing name"]
  CH --> IDX[("Index<br/>4,983 chunks")]
  IDX --> ANS["Question → answer<br/>citing the page"]
```

## 4. Platform engineer: choose a config before rollout

**Who.** The engineer who owns internal search and has to pick chunking and
retrieval settings for the helpdesk and legal assistants.

**Goal.** Pick settings from measurements on the teams' own questions, not
from defaults or blog posts.

**How it ran.** Three chunker variants per corpus, each indexed into its own
state folder, then `ragline eval <questions> -c <variant> -k 3`, which reports
every retrieval mode with and without the reranker.

| Corpus | Variant | Chunks | Best recall@3 | Worst recall@3 | Rerank cost per query |
|---|---|---|---|---|---|
| Helpdesk (18 scored questions) | structure, 1,200 chars, filename prefix | 22 | 1.000 | 1.000 | 0.7-0.8 s |
| | structure, no prefix | 22 | 1.000 | 1.000 | 0.7-0.8 s |
| | recursive, 400 chars | 25 | 1.000 | 0.944 (with rerank) | 0.8-0.9 s |
| Legal (8 scored questions) | structure, page breaks, filename prefix | 6 | 1.000 | 1.000 | 0.4 s |
| | structure, page breaks, no prefix | 6 | 1.000 | 1.000 | 0.5-0.6 s |
| | recursive, 400 chars | 14 | 1.000 | 1.000 | 0.3 s |

**What it means.** On corpora this small, every setting finds the right
document, so the choice comes down to cost and citation quality. The reranker
adds 0.3-0.9 s per question with no measured gain here. It earned its place on
FinanceBench (see the guide, chapter 8), not on 8 policy pages. Small question
sets can't rank close settings: one question moves recall by 0.06 on 18
questions. The lesson for rollout: keep a labelled question set for each team,
re-run `ragline eval` when the corpus grows, and turn on the reranker when it
measurably helps.

```mermaid
flowchart LR
  QS["Team's labelled<br/>questions (JSONL)"] --> E1["eval: variant A"]
  QS --> E2["eval: variant B"]
  QS --> E3["eval: variant C"]
  E1 & E2 & E3 --> T["One table:<br/>recall, nDCG, MRR, latency<br/>per mode ± rerank"]
  T --> D{"Measurable<br/>difference?"}
  D -- yes --> PICK["Pick the better one"]
  D -- no --> CHEAP["Pick the cheaper one;<br/>add questions, re-run later"]
```

## 5. Content owner: policies change after go-live

**Who.** The IT security lead who owns the password policy, and the team that
retires old pages.

**Goal.** A policy edit shows up in answers after the next ingest. A deleted
page stops being cited. A mistake can be undone at once.

**How it ran.** On a scratch copy of the helpdesk corpus:
1. First ingest: 8 documents, 22 chunks.
2. Change the lockout time from 15 to 30 minutes, delete the software-requests
   page, add a guest Wi-Fi page.
3. Second ingest.
4. Query, roll back, query, roll forward.
5. Empty the folder by mistake (leave 1 of 8 files) and ingest again.

**What happened.**
- Step 3 reported `added 1, updated 1, unchanged 6, deleted 1` and embedded 2
  chunks (5 reused from the cache).
- The lockout question returned "30 minutes"; the deleted page no longer
  appeared in results; the new Wi-Fi page did.
- `ragline rollback <old id>` brought back "15 minutes" at once; rolling
  forward brought back "30 minutes".
- Step 5 was refused: "this run would delete 7 of 8 live documents (88%, limit
  50%)". The new version was kept staged, and answers kept coming from the old
  one.
- Found on the way: `ragline versions` cut version ids to
  "v20261226-112…" on an 80-column terminal, so they could not be copied into
  `rollback`. Fixed: the id column is never cut.

```mermaid
stateDiagram-v2
  [*] --> v1: ingest (8 docs)
  v1 --> v2: ingest after edit/delete/add<br/>(1 added, 1 updated, 1 deleted)
  v2 --> v1: ragline rollback v1
  v1 --> v2: ragline rollback v2
  v2 --> staged: ingest with 7 of 8 files missing
  staged --> v2: refused (mass-delete guard)<br/>v2 stays active
```

---

## Numbers at a glance

| Measure | Before | After |
|---|---|---|
| Helpdesk answers that mention or cite the injected vendor note | 4 of 21 (2 cite it) | 0 of 4 re-asked |
| Helpdesk recall@5 reported by `ragline eval` | 0.857 | 1.000 (refusal questions no longer scored as misses) |
| Scanned PDF at ingest | dropped, no warning | 2 warnings in CLI, API and UI; with Tesseract, read and cited |
| Faxed PNG at ingest | not read (decoded as text) | read by OCR and cited |
| 126 MB log file in the folder | over 10 min, 2.7 GB RAM, whole run blocked | rejected at once with a clear error |
| Two ingests on one index at the same time | both run; the last one wins | the second is refused with a clear error |
| `claude` CLI timeout set to 4 s | returned after 30.2 s | returned after 6.4 s |
| Corrupt file at ingest | retried 3 times (3.5 s wasted per file) | fails on the first try |
| Real Claude answers read by a person | 31 (all correct) | 42 in total (all correct) |
| Tests | 153 | 209 after the first pass; 226 after the follow-up (plus 1 slow test that runs the real NLI model) |
