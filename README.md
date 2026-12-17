# Agentic Docs RAG Agent

An agent that reads the markdown documentation written by AI coding tools
(**Claude Code** and **GitHub Copilot**), merges it into one knowledge layer,
and answers questions about the project's decisions, rules, sensitive components
and data-structure changes - with sources.

## Why
Agentic coding tools base their decisions on md files (instructions, decision logs,
schemas) that developers rarely read, and each tool keeps its own files in its own folder.
This agent answers "what's going on here?" for developers and new team members.

## Architecture

**Offline preparation**
1. `ingest.py` - loads the docs of both tools (incl. hidden folders), tags each file with
   tool / file / modified time, splits by markdown headers then by size (512/64),
   embeds with Cohere `embed-multilingual-v3.0` (Hebrew + English) and stores in Pinecone.
2. `extract.py` - structured extraction: the LLM fills a Pydantic schema per section
   (decisions, rules, warnings, schema changes), each item with source (tool, file, header,
   line range) and date -> `data/knowledge.json` (135 items).

**Agent** (`workflow.py`, LlamaIndex event-driven Workflow)
- `validate` - empty/short questions stop immediately (no LLM call)
- `route` - LLM selector: **semantic** search vs **structured** query
- `semantic_search` - retrieve 8 -> similarity cutoff -> Cohere rerank to 4 -> quality gate
- `rewrite_query` - low score -> rewrite (Hebrew + English), max 2 retries,
  then a last try from the other direction (structured)
- `structured_search` - the LLM fills a query object (types, keywords, tool, days, latest);
  Python runs it over the JSON (full coverage + real date filtering).
  An empty time range is an honest answer, not a reason to fall back.
- `answer_from_chunks` / `answer_from_items` - answer with citations `[tool · file]`
- State: original question, attempt counter, tried routes, trace. Events carry only
  what the next step needs.

**UI** - `app.py` (Gradio, RTL): answer, route, sources and the step trace.

![workflow](docs/workflow.png)

Interactive version: [`docs/workflow.html`](docs/workflow.html) (download and open in a browser).

```mermaid
flowchart TD
  Q[Question] --> V{validate}
  V -- empty --> X[Stop]
  V --> R{router}
  R -- semantic --> S[vector search + rerank]
  S -- low score --> W[rewrite query] --> S
  W -- 2 retries failed --> ST
  S --> A1[answer from chunks]
  R -- structured --> ST[LLM query -> filter JSON]
  ST -- empty time range --> E[Stop: nothing in that period]
  ST -- no items --> S
  ST --> A2[answer from items]
  A1 --> OUT[answer + sources + trace]
  A2 --> OUT
```

## Run
```bash
uv sync
cp .env.example .env          # COHERE_API_KEY, PINECONE_API_KEY, PROJECT_DIR
uv run python ingest.py       # vector index
uv run python extract.py      # data/knowledge.json
uv run python app.py          # chat at http://127.0.0.1:7860
uv run python evals/run_evals.py
uv run python draw_flow.py    # docs/workflow.html
```
Dev helpers: `test_agent.py "question"` (verbose run in the terminal),
`mvp_app.py` (stage A chat), `workflow_stage_b.py` (stage B).

## Example questions
| Question | Route | Result |
|---|---|---|
| What is the main design color? | semantic | Purple (replaced blue) |
| Which font was chosen? | semantic -> structured | Rubik (found via fallback) |
| List all decisions made in the project | structured | 31 decisions from both tools |
| Which fields were added or removed from a task? | structured | tags, notes, subtasks, estimatedMinutes added; priority removed |
| What is the current RTL guideline? | structured | newest rule wins |
| Which components were marked sensitive? | structured | storage/load code, storage keys... |
| What changed in the last week? | structured | "No changes in the last 7 days; last update 2026-12-02" |

## Results
`evals/run_evals.py` (9 questions): **routing 9/9 (100%)**, **content 8/9 (89%)**.

## Design decisions
- **LLM:** Cohere Command (free trial key) instead of OpenAI (no credits).
  Cohere's tool-calling did not fill nested schemas reliably, so structured outputs use
  `LLMTextCompletionProgram` (JSON + example in the prompt, validated by Pydantic).
- **Embeddings:** multilingual model, because the docs mix Hebrew and English.
- **Quality gate:** threshold calibrated on real scores (0.1), not guessed.

## Stage B discussion
- **Splitting into steps:** one responsibility per step; split wherever there is a decision
  or a possible retry.
- **Must a step call the LLM?** No. Validation, vector search and running the structured
  query are plain code. The LLM is used only for routing, rewriting and answering.
- **Is state needed?** Yes: the original question (the answer must address it even after a
  rewrite), the attempt counter, which routes were tried, and the trace.
- **Event vs state:** events carry what the next step needs now (query, chunks, items);
  state holds what lives for the whole run.

## Reflection
- **Same question, three stages.** "What changed in the last week?" - stage A answered
  confidently and wrong (listed 2-week-old changes); stage B retried but was still wrong;
  stage C filters by real dates and answers honestly that nothing changed.
- **Questions it still fails:** "Which study domains exist?" - the list exists, but the docs
  call it "built-in domains" and the extracted items are in English, so neither the
  keywords nor the vector search match. Vocabulary mismatch is the main weakness.
- **Where routing slips:** list questions that don't sound like lists ("which X exist?")
  went to semantic search until I added "which options or values were defined" to the
  structured route's description.
- **A small change with a big effect:** the reranker gave the correct table chunk for the
  font question only 0.011 - the same as irrelevant chunks (~0.01). Lowering the threshold
  would bring back hallucinations, so instead the agent tries the structured layer after
  failed retries. Font question: failed -> passed; content 7/9 -> 8/9.
- **Model differences matter:** the same extraction code that expects tool calls failed on
  every section with this model; switching to JSON-in-prompt extracted 135 items.
- **Next upgrades:** row-level chunking for markdown tables, hybrid keyword search,
  extracting items in the original language (or translating keywords), de-duplicating items
  that appear in several files, and re-indexing only files whose hash changed.