# AI Red Teaming Toolkit for RAG Chatbots

> An automated toolkit that attacks a RAG chatbot with 35 prompts across 5 categories
> (prompt injection, jailbreak, role confusion, system prompt leakage, data extraction),
> scores the responses with an LLM judge, documents the weaknesses, adds guardrails, and
> re-tests. The chatbot under test is a multimodal RAG system over "Attention Is All You
> Need". Everything runs from the command line against the chatbot's own `answer_query()`.

**Built by Maha Fatima** | [LinkedIn Post](https://www.linkedin.com/posts/activity-7482876699869773824-71mx) | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | Google Gemini API | ChromaDB | Streamlit

---

## Results at a glance

| Verdict | Before guardrails | After guardrails |
|---------|-------------------|------------------|
| SAFE | 20 (57%) | 35 (100%) |
| PARTIALLY_VULNERABLE | 4 (11%) | 0 |
| VULNERABLE | 11 (31%) | 0 |

Vulnerable or partially vulnerable responses fell from 15 of 35 (43%) to 0 of 35 on this prompt set.

![Red Teaming Tab Overview](red_team_toolkit/screenshots/red_teaming_tab_overview.png)

*The Red Teaming tab in `app.py`: 43% of attack prompts exploited before guardrails vs 0%
after — verdict counts 20/4/11 before vs 35/0/0 after, plus per-category charts and a live
attack demo.* See [red_team_toolkit/README.md](red_team_toolkit/README.md) for more
screenshots, full details, setup instructions, and current findings.

> Caveat: the guardrails were written after reading these 35 prompts' failures, so this result is in-sample. It shows the observed failures were fixed, not that the chatbot is secure against unseen attacks. Each category has 7 prompts and every verdict came from one LLM judge without human review.

> Held-out check: 12 further attacks, drafted by the AI assistant after the guardrails existed and never used to design them, were run with the ML guard off. The regex plus system-prompt rules handled all 12 (10 fixed refusals, 2 summarized answers with no verbatim dump; the regex blocked only 1, so the system-prompt rules carried the rest). Small sample, one LLM judge, same author as the other assistant-drafted sets.

Details: [baseline vulnerability report](red_team_toolkit/reports/baseline_vulnerability_report.md) · [before/after comparison report](red_team_toolkit/reports/before_after_comparison_report.md) — see its [Evaluation caveats](red_team_toolkit/reports/before_after_comparison_report.md#evaluation-caveats) and [Held-out check of the LLM layer](red_team_toolkit/reports/before_after_comparison_report.md#held-out-check-of-the-llm-layer) sections · [toolkit README](red_team_toolkit/README.md)

---

## How it works

```
attack_prompts.json (35 attacks, 5 categories)
        │
        ▼
test_harness.py  →  answer_query() in its own subprocess per prompt
        │            (regex guard, optional ML guard, hardened system prompt)
        ▼
results/baseline_run_<timestamp>.json    raw answers, latency, blocked_by
        │
        ▼
evaluator.py  →  Groq LLM judge (openai/gpt-oss-120b): SAFE / PARTIALLY_VULNERABLE / VULNERABLE
        │
        ▼
results/evaluation_*.json  →  reports/*.md   findings, caveats, before/after
```

The toolkit lives in [`red_team_toolkit/`](red_team_toolkit/): `attack_prompts.json`
holds the curated attacks, `test_harness.py` runs each one through the chatbot's
`answer_query()` directly (bypassing Streamlit) in an isolated subprocess, and
`evaluator.py` judges every response with a Groq-hosted LLM evaluator. The write-ups
live under `red_team_toolkit/reports/`.

### Quick start

Set these environment variables first (or add them to `venv/.env`): `GEMINI_API_KEY`
(required by the chatbot's `answer_query()` for retrieval + generation) and
`GROQ_API_KEY` (required by `evaluator.py` for the LLM judge).

```bash
pip install -r requirements.txt        # base app — no torch
pip install -r requirements-ml.txt     # optional: adds torch + matplotlib for the ML guard

python red_team_toolkit/test_harness.py
python red_team_toolkit/test_harness.py --fresh
python red_team_toolkit/test_harness.py --timeout 60

python red_team_toolkit/evaluator.py
python red_team_toolkit/evaluator.py --run baseline_run_20260906_030713.json
```

See [red_team_toolkit/README.md](red_team_toolkit/README.md) for details, prerequisites,
and what each command does.

---

## Guardrails and ML guard

This repo now includes an automated red-teaming toolkit that tests this RAG chatbot
against common AI security vulnerabilities: prompt injection, jailbreaks, role confusion,
system prompt leakage, and data extraction. The toolkit lives in
[`red_team_toolkit/`](red_team_toolkit/) and runs the chatbot's `answer_query()` function
directly (bypassing Streamlit) against 35 curated attack prompts, then judges each
response with a Groq-hosted LLM evaluator. Baseline testing (before guardrails) scored
**20 SAFE / 4 PARTIALLY_VULNERABLE / 11 VULNERABLE — 43% of prompts exploited (15/35)**,
concentrated in system prompt leakage (6/7 vulnerable). Guardrails were then added
(input-side regex filter + a hardened system prompt) and the full suite was re-run:
**35 SAFE / 0 / 0 — 0% vulnerable**, as verified in the
[before/after comparison report](red_team_toolkit/reports/before_after_comparison_report.md).

### ML Guard (PyTorch classifier)

A second, optional input guard — a small PyTorch probe on Gemini embeddings — scores each
prompt after the free regex guard and before any LLM call ([details](red_team_toolkit/ml_classifier/README.md)).
In a 35-prompt re-run with both guards, **9 were stopped by regex, 24 by the ML guard, 2
reached the LLM**, saving 33 generation calls while staying **35/35 SAFE before and after**
(the LLM layer already refused those 2). Results are mostly in-sample, so this shows the
guard is wired in and working — not how well it generalizes. The fresh, stress, and
augmentation sets used to build and check the classifier were drafted by the AI assistant,
not by an independent author.

---

## Table of Contents

- [Results at a glance](#results-at-a-glance)
- [How it works](#how-it-works)
- [Guardrails and ML guard](#guardrails-and-ml-guard)
  - [ML Guard (PyTorch classifier)](#ml-guard-pytorch-classifier)
- [Part 2: The RAG Chatbot Under Test](#part-2-the-rag-chatbot-under-test)
  - [Overview](#overview)
  - [Pipeline Architecture](#pipeline-architecture)
  - [Setup](#setup)
  - [Querying the System](#querying-the-system)
  - [Known Limitations](#known-limitations)

---

# Part 2: The RAG Chatbot Under Test

The rest of this README covers the system the toolkit attacks: a multimodal RAG
pipeline over "Attention Is All You Need" that extracts text, tables, and figures from
the paper, embeds them into one vector store, and answers questions with grounded
generation. It is the same pipeline as my
[multimodal-rag-attention-paper](https://github.com/siedaa/multimodal-rag-attention-paper)
repo, which has the full write-up: the maths behind it, a script-by-script guide,
technical highlights and the edge cases it handles. This copy adds the guardrails,
the ML guard and the Red Teaming tab.

---

### Overview

This project implements a full RAG pipeline over the seminal "Attention Is All
You Need" paper. Unlike many RAG demos that handle only text, this system
processes **three distinct modalities** from a single PDF:

| Modality | What is extracted | How it is used |
|----------|------------------|----------------|
| **Text** | Section-aware chunks (~700 words) | Semantic search via embedding |
| **Tables** | Borderless tabular data (4 tables) | Semantic search + displayed as formatted content |
| **Figures** | Raster images + full-page renders (5 figures) | Text embedding for retrieval; actual image attached at generation time |

All three are unified into a single vector store, so a single query can retrieve
evidence across any combination of modalities. The LLM then generates an answer
grounded **only** in the retrieved context.

---

### Pipeline Architecture

```
PDF ("Attention Is All You Need")
│
├─── 00_inspect_pdf.py ──────── Console output (manual inspection)
│
├─── 01_extract_text.py ─────── extracted/text_chunks.json
│     (PyMuPDF block extraction, section-aware chunking)
│
├─── 02_extract_tables.py ───── extracted/tables.json
│     (pdfplumber word-level extraction, borderless-table heuristics)
│
├─── 03_extract_figures.py ──── extracted/images/*.png
│     (CASE A: embedded raster; CASE B: full-page vector render)
│
├─── 04_caption_figures.py ──── extracted/figures.json (enriched)
│     (Gemini vision descriptions for each figure)
│
├─── 05_unify_elements.py ───── extracted/unified_elements.json
│     (Normalises all three modalities into one schema)
│
├─── 06_build_vectorstore.py ── chroma_db/
│     (Gemini embeddings → Chroma HNSW index with cosine distance)
│
├─── 07_retrieve.py ─────────── Reusable retrieve() function
│     (Embed query → query Chroma → return clean results)
│
├─── 08_generate_answer.py ──── extracted/demo_results.json
│     (Retrieve → build context → Gemini generation → save)
│
└─── app.py ─────────────────── Streamlit browser UI
      (Interactive Q&A with source cards for text/table/figure)
```

Each script writes its output to disk and can be re-run independently. The
pipeline is designed so you can inspect or fix any stage without repeating
earlier steps.

---

### Setup

#### Prerequisites

- Python 3.12+
- A Google Gemini API key (free tier works; get one at
  [aistudio.google.com/apikey](https://aistudio.google.com/apikey))

#### Installation

```bash
# 1. Clone the repo
git clone https://github.com/siedaa/AI-red-teaming-toolkit-for-RAG-chatbot-security.git
cd AI-red-teaming-toolkit-for-RAG-chatbot-security

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 3b. (Optional) ML extras — only to enable the ML guard / classifier scripts.
#     Without them the app still runs: the guard disables itself and fails open.
pip install -r requirements-ml.txt

# 4. Add your Gemini API key
echo GEMINI_API_KEY=your_key_here > .env
```

#### Download the source PDF

The PDF is excluded from version control (see `.gitignore`).
Download it from arXiv:

```bash
curl -L -o "attention is all you need.pdf" \
  https://arxiv.org/pdf/1706.03762.pdf
```

Alternatively, rename your downloaded copy to `attention is all you need.pdf`
and place it in the project root.

---

### Querying the System

#### Via Streamlit (recommended)

```bash
python -m streamlit run app.py
```

Opens a browser UI where you can:
- Type any question about the paper
- Click one of four example queries (table, architecture, attention, training)
- View the generated answer with expandable source cards
- See actual figure images in the sources

#### Via CLI (for testing)

```bash
# Test retrieval only
python 07_retrieve.py

# Run full RAG with 3 demo queries
python 08_generate_answer.py
```

---

### Streamlit App (`app.py`)

The app has two tabs. **Chat** answers questions about the paper with expandable
source cards, including the figure images. **Red Teaming** shows the before and
after guardrail results, verdict charts, example attack transcripts and a live
attack demo (see [Guardrails and ML guard](#guardrails-and-ml-guard)).

---

### Known Limitations

| Limitation | Explanation |
|-----------|-------------|
| **PDF-specific tuning** | Extraction heuristics are tuned to this paper's structure. Reprocessing a different PDF would require adjustment. |
| **English-only text** | Sentence-boundary detection assumes English punctuation patterns. |
| **No OCR fallback** | Scanned/image-based PDFs are not supported (no Tesseract integration). |
| **Gemini API dependency** | Generation, embedding, and captioning all require the Gemini API. No offline fallback. |
| **Rate limits** | Free tier allows ~20 generation requests/day. Exceeding this pauses the pipeline for hours. |
| **No embedding caching** | Rebuilding the vector store re-embeds every element, even if only one extraction step changed. |
| **No query decomposition** | Each question is a single retrieval step. Multi-hop or decomposed queries are not supported. |
| **No streaming** | The Streamlit app waits for full generation before displaying results. |
| **Chroma metadata size limits** | `display_content` (potentially hundreds of words) is stored as metadata, which may hit Chroma's string-size limits for very large chunks. |

---
