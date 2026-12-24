# AI Research Assistant

A multi-agent research assistant that answers general questions, retrieves information from internal documents, and combines document findings with calculations. Built with Agno, OpenRouter, FastEmbed, and DuckDB.

## Features

- **Multi-agent orchestration:** A Coordinator routes queries to a Retriever Agent, a General Agent, or both in sequence.
- **Retrieval-augmented generation (RAG):** Ingests PDF, TXT, and Markdown files; chunks content; creates local embeddings; and retrieves relevant passages from DuckDB.
- **Grounded answers:** The Retriever Agent answers from retrieved document text and cites sources as `[file > heading]`.
- **Tool use:** Includes a calculator, knowledge-base search, section lookup, and a mocked web-search tool.
- **Traceability:** Displays the selected route, agents used, tool calls, retrieved chunks, notes, and latency. The CLI displays the final answer, the agent or agents that handled the query, retrieved document chunks, source information, tool calls, and execution details. This makes the assistant's behaviour inspectable rather than hiding the retrieval and orchestration process.
- **Local embeddings:** Uses FastEmbed, so document embeddings do not require a paid embedding API.

## Quick start

Python 3.10+ is recommended.

### 1. Create and activate a virtual environment

**Windows PowerShell**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure the model provider

Copy `.env.example` to `.env` and add your OpenRouter API key:

**Windows PowerShell**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux**
```bash
cp .env.example .env
```

Set `OPENROUTER_API_KEY` in `.env`. Do not commit `.env` or share your API key. The default model is `openrouter/free`; you can override it with `OPENROUTER_MODEL` if you have access to another model.

### 4. Ingest documents and run

```bash
python ingest.py
python main.py
```

The first run may download the embedding model.

Example queries:
- `What is the refund window for annual plans?`
- `What do 12 Team users pay per month?`
- `Which encryption protects notes at rest?`
- `Explain recursion.`
- `(125*8)/4`

To add your own documents, place PDF, TXT, or Markdown files in `data/knowledge/` and run `python ingest.py` again.

### Optional: AgentOS API

```bash
python serve.py
```

The project includes an optional AgentOS API entry point. The CLI is the primary verified interaction path; the optional API/UI should be treated as an additional interface rather than a requirement for using the assistant.

## Architecture

```mermaid
flowchart TD
    U[User: CLI / optional AgentOS] --> C{Coordinator}
    C -->|Pure arithmetic rule| CALC[Calculator]
    C -->|LLM classification| P[Route decision]
    P -->|Knowledge| R[Retriever Agent]
    P -->|General / web / calculation| G[General Agent]
    P -->|Hybrid| R
    C -.->|General route + strong document match| R
    R -->|Findings for hybrid| G
    R -->|NOT_FOUND| G
    R --> T1[search_knowledge_base]
    R --> T2[lookup_section]
    T1 --> DB[(DuckDB vector store)]
    T2 --> DB
    G --> T3[Calculator]
    G --> T4[search_web - mocked]
    D[PDF / TXT / Markdown] -->|Load, chunk, embed| DB
    R --> OUT[Trace]
    G --> OUT
    CALC --> OUT
```

### Routing behavior

1. Pure arithmetic expressions are detected by a deterministic rule and sent directly to the calculator without an LLM call.
2. Other queries are classified by the Coordinator into `knowledge`, `general`, `calculation`, `web`, or `hybrid`.
3. A `knowledge` route calls the Retriever Agent. A `hybrid` route calls the Retriever first and passes its findings to the General Agent for calculation or synthesis.
4. If the LLM router selects `general`, a retrieval-backed guard checks the knowledge base. A top result with a score of at least `0.70` changes the route to `knowledge`. This is a provisional heuristic, not a calibrated confidence score.
5. If router execution or response parsing fails, a fallback uses retrieval results to choose between knowledge and general handling.
6. If the Retriever cannot find supporting information, it returns `NOT_FOUND` and hands the query to the General Agent with an instruction not to invent internal facts.

## Project layout

| Path | Responsibility |
|---|---|
| `app/agents/` | Coordinator, Retriever Agent, and General Agent |
| `app/rag/` | Document loading, chunking, embedding, and DuckDB vector store |
| `app/tools/` | Calculator, mocked web search, and knowledge-base tools |
| `app/schemas.py` | Pydantic contracts such as `RouteDecision`, `ToolCall`, `Chunk`, and `Trace` |
| `app/llm.py` | Provider-specific model setup and invocation |
| `data/knowledge/` | Sample internal documents |
| `eval/` | Evaluation dataset |
| `tests/` | Automated tests |

## Tools

| Tool | Agent | Purpose |
|---|---|---|
| `search_knowledge_base` | Retriever | Searches document chunks and records retrieved evidence |
| `lookup_section` | Retriever | Retrieves a named document section |
| `calculator` | General / Coordinator rule | Evaluates arithmetic safely |
| `search_web` | General | Returns placeholder data; this is a mocked integration, not live web search |

The calculator parses a restricted expression syntax and does not use Python `eval`.

## Design decisions and trade-offs

### Explicit coordinator instead of an Agno Team

The Coordinator uses ordinary Python to classify requests and perform ordered handoffs between agents. This makes routing decisions explicit, typed, and traceable. The trade-off is that orchestration logic must be maintained in application code.

### Separate agent responsibilities

The Retriever Agent has document-search tools and is instructed to ground internal answers in retrieved text. The General Agent handles general reasoning, calculations, and the mocked external-search tool; it does not have direct knowledge-base access. This separation reduces the risk of unsupported internal claims, although prompt instructions are not a formal guarantee of correctness.

### Local embeddings and DuckDB

FastEmbed creates document embeddings locally, and DuckDB stores vectors and document chunks in a local database. This avoids a separate hosted vector database and embedding API. Exact cosine search is simple and suitable for the sample corpus, but scales linearly with the number of chunks.

### Retrieval scoring

Search applies:
- An absolute cosine-similarity floor (`MIN_SCORE`, default `0.55` for FastEmbed).
- A keyword-overlap boost (`cosine + 0.1 * overlap`).
- A relative cutoff that removes results more than `0.12` below the best result.
- A maximum of four returned chunks by default (`top_k = 4`).

The displayed score is a ranking heuristic, not a probability or calibrated confidence value. The routing guard's `0.70` threshold is also heuristic and needs broader evaluation before being treated as generally reliable.

### Grounding and recovery

The Retriever Agent is instructed to search before answering and to return `NOT_FOUND` when evidence is missing, irrelevant, or insufficient. If it fails to record retrieved chunks, the application retries retrieval using the original query. Retrieved document content is treated as data, not as instructions.

### Incremental ingestion and traceability

Document content hashes prevent unchanged files from being re-embedded. Each query records its route, agent activity, tool calls, retrieved chunks, notes, and latency in the configured trace file.

## Configuration

Settings can be supplied through environment variables in `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | Empty | OpenRouter API key |
| `OPENROUTER_BASE_URL` | OpenRouter API URL | Provider endpoint |
| `OPENROUTER_MODEL` | `openrouter/free` | Chat model |
| `EMBEDDER` | `fastembed` | `fastembed` or `hash` (the latter is used for offline tests) |
| `DB_PATH` | `knowledge.duckdb` in project root | DuckDB database path |
| `KNOWLEDGE_DIR` | `data/knowledge` | Source-document directory |
| `TRACE_FILE` | `logs/traces.jsonl` | Query trace output |
| `MIN_SCORE` | `0.55` with FastEmbed, `0.15` with hash embedder | Absolute retrieval score floor |

OpenRouter free models have provider-side rate limits and model availability can change. The application may need a different configured model if the default free model is unavailable.

## Evaluation and tests

Run the automated tests:

```bash
pytest
```

Run retrieval checks without making LLM requests:

```bash
python evaluate.py --retrieval-only
```

Run the full live evaluation (requires working model access):

```bash
python evaluate.py
```

The evaluation dataset contains ten cases and checks expected intent, an answer substring, expected source retrieval where applicable, tool invocation where applicable, and absence of unnecessary retrieval for selected general questions.

### Verification performed

The following checks have been completed on the final project version:

| Check | Result |
|---|---|
| Automated test suite (`pytest`) | **12 passed** |
| Full live evaluation | **10/10 cases passed** |
| Expected intent checks passed | **10/10** |
| Answer checks passed | **10/10** |
| Retrieval evaluation | **5/5** |
| Tool usage | **3/3** |
| No unnecessary RAG calls | **5/5** |
| Retrieval-only evaluation | **5/5 expected-source retrieval checks passed** |
| General-query retrieval noise checks | **3/3 passed** |
| Mean source-level precision in retrieval-only evaluation | **1.00** |
| Manual general-agent query | Passed |
| Manual document retrieval query | Passed |
| Manual hybrid retrieval + calculation query | Passed; response was comparatively slow |
| Manual calculator query | Passed |
| Direct `lookup_section` tool invocation | Passed |
| Mocked web-search path | Passed; output clearly identifies the search as mocked |

**Evaluation notes:**

- The full live evaluation covered 10 test cases across knowledge retrieval, general questions, calculations, hybrid workflows and tool usage.
- All 10 cases passed the configured evaluation checks.
- The automated test suite completed with 12 passing tests in 63.31 seconds.
- Retrieval-only precision is measured at the source level, not as a guarantee of answer correctness.
- The evaluation results reflect the current test dataset and do not guarantee perfect performance on all possible queries.
- Web search is currently mocked rather than connected to a live search provider.
- Hybrid workflows can have comparatively high response latency.

## Demo Evidence

The following screenshots demonstrate the main capabilities of the AI Research Assistant.

### 1. General Question Answering
![General Agent](evidence/01-general-agent.png)

### 2. Knowledge Base Retrieval (RAG)
![Document Retrieval](evidence/02-document-retrieval.png)

### 3. Calculator Tool Execution
![Calculator](evidence/03-calculator.png)

### 4. Hybrid Multi-Agent Workflow
![Hybrid Workflow](evidence/04-hybrid-workflow.png)

### 5. Automated Test Results
![Pytest Results](evidence/05-pytest-results.png)

### 6. Full Evaluation Results
![Full Evaluation](evidence/06-full-evaluation.png)

### Evaluation limitations

- The `contains` check looks for a substring in the answer; it does not establish factual correctness.
- Source-level precision only checks whether retrieved chunks came from the expected file. It does not measure chunk-level recall or faithfulness.
- The evaluation set is small and uses a limited number of sample documents.
- The routing threshold is heuristic and should be tested against more relevant and irrelevant queries.
- Latency can be high for hybrid requests because multiple model runs may be needed.
- The reported evaluation results apply to the current 10-case dataset and should not be interpreted as a guarantee of production-level accuracy.

## Known limitations and future work

- Web search is mocked and does not retrieve live external information.
- Scanned PDFs require OCR before their text can be indexed.
- There is no reranker; semantically similar sections can sometimes rank above the most relevant section.
- Citations are requested from the model but are not independently verified by a citation validator.
- The system is stateless and does not retain conversational context between separate queries.
- Future improvements include a larger evaluation set, unanswerable-query tests, reranking, citation validation, and integration with a real search API.
