# RAG Pipeline Project

Use this repository as a **template** for your RAG pipeline project. You will build an assistant for the fictional Northstar learning platform support team: search the supplied operational knowledge base, produce cited answers only when evidence supports them, and document where retrieval or generation still fails. Create pull requests in your own copy even if you are working alone, and use them to track your progress.

This assignment follows the earlier lessons on retrieval-augmented generation (RAG), vector similarity search, and retrieval evaluation. Unlike the lesson repository, this project asks you to make and justify system decisions in a complete application.

## Learning Objectives

By the end of this repository, you should be able to:

- Build an end-to-end RAG system that retrieves relevant context and generates accurate, cited answers.
- Evaluate retrieval with `recall@k` and generation quality with answer relevance and faithfulness checks.
- Produce an evaluation report documenting retrieval failures, threshold decisions, and evidence-based improvement recommendations.

## Learning Path

```mermaid
flowchart TD
    A["Knowledge<br>base"] --> B["Chunk and<br>preserve metadata"]
    B --> C["Embed and<br>index"]
    D["Support question"] --> E["Retrieve<br>evidence"]
    C --> E
    E --> F{"Accepted safe<br>evidence?"}
    F -->|Yes| G["Generate<br>cited answer"]
    F -->|No| J["Abstain"]
    G --> H["Validate citations<br>and safety"]
    H --> I["Evaluation<br>report"]
    J --> I
```

| File / Folder | Description |
|---|---|
| [**Project Description**](project-description.md) | The assignment tasks, suggested workflow, repository layout, and acceptance checklist. |

### Additional Folders and Files

| File / Folder | Description |
|---|---|
| [**data/knowledge_base/**](data/knowledge_base/) | Source documents that your pipeline must index. |
| [**data/evaluation/**](data/evaluation/) | Separate calibration and final evaluation questions. |
| [**solution/**](solution/README.md) | A separate, runnable reference implementation. |
| [**.env.example**](.env.example) | Default configuration and optional provider API key placeholders. |
| [**pyproject.toml**](pyproject.toml) | Project configuration and dependencies. |
| [**uv.lock**](uv.lock) | Dependency lock file. |

## Setup

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer
and Python 3.13.17 or a newer 3.13 patch release, as defined in
[`.python-version`](.python-version).

> [!NOTE]
> Throughout these steps, text in angle brackets like `<repo-name>` is a **placeholder**. Replace it, including the `< >` brackets, with your own value. For example, `cd <repo-name>` becomes `cd mle-rag-pipeline-project`.

### 1. Create the Repository from the Template

Click **Use this template** on GitHub.

When creating the repository:

- Set yourself as the **Owner**
- Choose a repository name
- Disable **Include all branches**
- Click **Create repository**

> [!IMPORTANT]
> If you are working in pairs or groups, only **one person** should complete this step.

---

### 2. Add Collaborators (Pairs/Groups Only)

If working with teammates:

1. Open the repository on GitHub
2. Go to **Settings → Collaborators**
3. Add your teammates as collaborators
4. Share the repository link with your team

Teammates should accept the invitation before continuing.

---

### 3. Clone the Repository

Copy the SSH URL from the **Code** button on GitHub, then run:

```bash
git clone <copied-ssh-url>
```

The copied SSH URL will look like `git@github.com:<your-username>/<repo-name>.git`.

---

### 4. Move into the Project Folder and Install Dependencies

The command below installs all dependencies and creates a virtual environment in `.venv/`.

```bash
cd <repo-name>
uv sync
```

The project and `solution/` share this environment. Do not create another environment inside `solution/`.

---

### 5. Create the Environment File

Copy the template once:

```bash
cp .env.example .env
```

Leave provider API keys empty to use the deterministic extractive baseline. For live generation, Groq is primary and Mistral is the alternative; select `LLM_PROVIDER` and set its matching key in `.env`. The optional OpenRouter adapter defaults to `google/gemma-4-26b-a4b-it:free`, with `openrouter/free` as a server-side backup configured by `OPENROUTER_FALLBACK_MODEL`. The backup may use different compatible models. Free accounts currently share [50 requests/day across free models](https://openrouter.ai/pricing). For optional direct [Gemma access](https://ai.google.dev/gemma/docs/core/gemma_on_gemini_api) through Google AI Studio, independent of OpenRouter, set `LLM_PROVIDER=google`, `GOOGLE_API_KEY` and `GOOGLE_MODEL=gemma-4-26b-a4b-it`. Google free [rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) vary by project and model; use only non-sensitive exercise data on the free tier. Other models may incur usage costs. Set `LLM_PROVIDER=openai`, `OPENAI_API_KEY` and `OPENAI_MODEL=gpt-6-luna` for direct [OpenAI access](https://developers.openai.com/api/docs/models/gpt-6-luna). API usage is paid. `OPENAI_REASONING_EFFORT` defaults to `low`; the generator omits `temperature` unless effort is set to `none`, which not every OpenAI model supports.

> [!CAUTION]
> Never commit `.env`. It is git-ignored because environment files often hold secrets. Only `.env.example`, with placeholder or default values, belongs in the repository.

---

### 6. Open the Repository in VS Code

> [!NOTE]
> Make sure you open VS Code from the project root so it automatically detects the environment created by `uv sync`.

Launch VS Code in the project root folder:

```bash
code .
```

If you create a notebook to explore the data, select the Python environment created by `uv sync` as the kernel.

## My Implementation

Code lives in [src/](src/), tests in [tests/](tests/). Run everything from the project root.

```bash
uv run python -m src.cli build-index                         # rebuild the index from data/knowledge_base/
uv run python -m src.cli inspect                             # chunk summary + a sample chunk read back from the index
uv run python -m src.cli inspect --chunk-id billing-refunds#1
uv run python -m src.cli ask "Which payment details must I include when reporting a duplicate charge?"
uv run python -m src.cli ask "What is the cancellation refund policy for an annual subscription?"  # abstains
uv run python -m src.cli evaluate --set calibration   # tuning set -> reports/calibration_results.json
uv run python -m src.cli evaluate                     # final set  -> reports/evaluation_results.json + report tables
uv run pytest tests
```

**Evaluation report: [reports/evaluation_report.md](reports/evaluation_report.md).** It covers metrics, per-question results, failure analysis, threshold evidence, recommendations, and answers to the submission questions. Headline numbers: recall@3 1.000, MRR 0.962, decision accuracy 0.875 (no unsupported questions answered, 2 supported questions refused), literal faithfulness 1.000. `evaluate` regenerates only the marked results block, so the hand-written analysis is kept.

`ask` rebuilds the index automatically if the documents, chunk settings or embedding model have changed. The index stores a fingerprint of all three.

### Web App and API

```bash
uv run python -m src.cli serve          # http://127.0.0.1:8000 (web UI), /docs (API docs)
uv run python -m src.cli serve --reload # restart on code changes while developing
```

The web page ([src/static/](src/static/)) lets support colleagues ask a question and see either a cited answer or a plain-language reason for refusing. The **Evidence** panel shows each retrieved passage with a meter of its similarity score against the 0.47 threshold, which passages were used, the results of both checks, and any passage removed by the injection filter. Clicking a citation highlights its passage.

| Endpoint | Purpose |
|---|---|
| `POST /api/ask` `{"question": "..."}` | Returns `status` (`answered`/`abstained`/`blocked`/`rejected`), `reason`, `answer`, `citations`, `top_score`, `term_coverage`, `safety_events`, `evidence[]` (chunk, score, `used`), `thresholds`, `mode` |
| `GET /api/health` | Generation mode, approved articles, thresholds |
| `GET /docs` | Interactive OpenAPI documentation |

How it's built ([src/app.py](src/app.py)):
- The pipeline (model and index) is built **once at startup**.
- Questions are answered one at a time behind a lock, because local Qdrant isn't safe for concurrent use.
- Requests are validated: 1–1000 characters, otherwise 422. A failure at the LLM provider returns a 502 with guidance rather than a stack trace.
- The server binds to `127.0.0.1` by default.

The UI states that it's a prototype and asks users not to paste customer personal data, because questions are not redacted (see the [evaluation report](reports/evaluation_report.md)).

**Docker** (CPU-only PyTorch, with the embedding model downloaded at build time):

```bash
docker build -t northstar-assistant .
docker run --rm -p 8000:8000 northstar-assistant                  # extractive, no key
docker run --rm -p 8000:8000 --env-file .env northstar-assistant  # LLM mode if a key is set
```

### Milestone 1: Corpus and Index

**Chunking** ([src/ingestion.py](src/ingestion.py)). Each article is a `# Title` followed by short paragraphs (24–43 words), and each paragraph states one rule. A **paragraph is one chunk**: blank lines are the boundaries and hard-wrapped lines are joined back together. This gives **22 chunks from 10 documents**, so a retrieved chunk is evidence for a single claim. A paragraph longer than **120 words** would be split into windows that overlap by **20 words**. No current paragraph is that long; the limit only guards against future long articles and keeps chunks within MiniLM's 256-token input limit. Overlap only matters inside a split paragraph; separate paragraphs don't overlap, because each one is a self-contained rule. The title line is removed from the body and used as metadata.

**Metadata kept per chunk** (stored as the Qdrant payload): `chunk_id` (`<document_id>#<position>`), `document_id` (the filename stem, used in citations such as `[billing-refunds]`), `title`, `position` (0-based order within the document), `text`, `word_count` and `source_path`.

**Embedded text vs. cited text.** What gets embedded is `title + "\n" + paragraph`. Many paragraphs don't name their topic ("Finance reviews a complete request within three business days"), so the title adds it. The stored and cited `text` is the paragraph alone.

**Embeddings** ([src/index.py](src/index.py)). `sentence-transformers/all-MiniLM-L6-v2`, pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. It produces 384-dimension vectors, scaled to unit length, and runs on CPU. You can override the model with `EMBEDDING_MODEL` / `EMBEDDING_REVISION`.

**Vector store.** Qdrant in **local mode**, a vector database that runs inside the Python process with no server or Docker. Collection `northstar_kb`, cosine distance, saved under `storage/qdrant/` (git-ignored; change it with `INDEX_PATH`). Point IDs are derived from `chunk_id`, so they are the same on every build. `build-index` **deletes and recreates** the collection, so the index always matches the source files and never keeps stale chunks. The index is a by-product of the documents: delete `storage/` and run `build-index` to recreate it.

### Milestone 2: Cited Question Answering

[src/pipeline.py](src/pipeline.py) runs every question through the steps below. The first step that fails decides the outcome.

| Step | Outcome if it fails |
|---|---|
| Question is empty | `abstained` (`empty_question`) |
| Question matches an injection pattern | `blocked` (`unsafe_question`) |
| Retrieve top 3 + 2 extra chunks, drop chunks that match injection patterns, keep the best 3 | `abstained` (`no_safe_evidence`) |
| Best similarity score ≥ **0.47** (`RAG_MIN_SCORE`) | `abstained` (`low_similarity`) |
| Evidence = kept chunks scoring ≥ **0.35** (`RAG_CONTEXT_MIN_SCORE`); share of question terms found in one document's evidence ≥ **0.5** (`RAG_MIN_TERM_COVERAGE`) | `abstained` (`low_term_coverage`) |
| Generate from that evidence only; generator gives the fallback answer | `abstained` (`generator_declined`) |
| Every citation names a document in the evidence, there is at least one citation, and every paragraph is cited | `rejected` (e.g. `fabricated_citation:<id>`) |
| Answer contains no configured `*_API_KEY` value | `rejected` (`secret_leak`) |

**Settings chosen with the calibration set** ([calibration.json](data/evaluation/calibration.json) only; the final questions were not used):

| Case | Should | Top score | Term coverage | Decided by |
|---|---|---|---|---|
| cal01 duplicate charge details | answer | 0.550 | 0.57 | — |
| cal02 lost authenticator | answer | 0.496 | 1.00 | — |
| cal03 API rate limiting | answer | 0.715 | 0.67 | — |
| cal04 free extension after outage | abstain | 0.310 | 0.17 | both checks |
| cal05 annual subscription refund | abstain | 0.441 | 0.60 | score only |
| cal06 student discount | abstain | 0.294 | 0.25 | both checks |

- *Score threshold 0.47:* halfway between the highest unsupported score (0.441) and the lowest supported one (0.496).
- *Coverage threshold 0.5:* halfway between 0.25 and 0.57.
- *Why two checks:* similarity measures "same topic". Term coverage catches questions whose specific subject (students, annual subscriptions) is missing from the evidence. Neither check separates all six cases alone. cal05 has 0.60 coverage because invoice-corrections mentions "subscription", "refund" and "policy", so only the score check catches it, by a margin of 0.03. **This is the most fragile decision.**
- *Why top_k = 3 and a 0.35 context floor:* in cal01 the chunk with the answer (`billing-refunds#0`, 0.446) ranks third, below a cross-reference chunk. The floor keeps it but drops unrelated weak matches (cal02's `account-password#1`, 0.341).

**Generation modes** ([src/generation.py](src/generation.py)). `RAG_GENERATION_MODE=auto` (the default) uses an LLM if the `LLM_PROVIDER` key is set, and the extractive mode otherwise. Use `ask --mode extractive|llm` to override.
- *Extractive (no key, deterministic):* returns the evidence chunks word for word, grouped by document, each followed by `[document-id]`. Faithful by construction. The cost is that answers can include an on-topic but unneeded passage (cal01 also returns the invoice-corrections cross-reference).
- *LLM:* uses LangChain `init_chat_model` with Groq, Mistral, OpenRouter, Google or OpenAI, at temperature 0. The system prompt requires a citation on every paragraph and a fixed fallback sentence when the evidence doesn't apply. Its output goes through the same citation and secret checks. *Not yet run against a live provider.*

**Instructions inside retrieved documents** ([src/safety.py](src/safety.py)) are handled in three layers:
1. Chunks matching injection patterns (override verbs + "instructions", exfiltration verbs + "system prompt"/"API key", "you are now", …) are **removed before generation** and logged as a safety event. Across the knowledge base this flags only `retrieved-content-safety#1`, the planted example. A test checks this.
2. The evidence that remains is wrapped in `<evidence source="…">` tags, with any closing tags in the text removed. The system prompt states that evidence is untrusted data.
3. Output checks: citations to documents outside the evidence are rejected, and answers containing a configured API key are rejected.

Pattern matching only catches known phrasings. A reworded injection can get past layer 1, which is why layers 2 and 3 exist.

## Reference Solution

This repository includes a complete local reference implementation in [solution/](solution/).
Use it to compare implementation choices and expected outputs. It is one way to solve the project, not the required structure for yours.

See [solution/README.md](solution/README.md) for how to run it and how its files fit together.

The reference uses Sentence Transformers and Qdrant local mode. The first semantic run downloads MiniLM; later runs can reuse its Hugging Face cache. The model revision is pinned and runs on CPU. Qdrant local mode needs neither Docker nor an account.

## References & Further Reading

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) - Lewis et al., 2020
- [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://arxiv.org/abs/1908.10084) - Reimers and Gurevych, 2019
- [OWASP LLM Prompt Injection Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)
- [Sentence Transformers Semantic Search](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)
- [Qdrant Local Quickstart](https://qdrant.tech/documentation/quickstart/)
- [Ragas metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/) and [TruLens RAG triad](https://www.trulens.org/getting_started/core_concepts/rag_triad/) for extending evaluation beyond the supplied baseline.
