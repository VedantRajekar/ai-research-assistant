

# AI Research Assistant

An AI-powered multi-agent research assistant built using the **Agno framework** and OpenRouter. It coordinates specialist agents to answer general questions, retrieve information from internal documents, and perform calculations using dedicated tools.

The application combines Retrieval-Augmented Generation (RAG), local embeddings, persistent user memory, and tool-based execution.

## Features

- **Agno multi-agent orchestration:** Uses Agno Team in coordinate mode to delegate tasks to specialist agents.
- **Retriever Agent:** Searches internal documents using FastEmbed embeddings and DuckDB.
- **General Agent:** Handles general reasoning and external information requests using a mocked web-search integration.
- **Calculator Agent:** Performs arithmetic through a dedicated calculator tool.
- **Retrieval-Augmented Generation (RAG):** Loads, chunks, embeds, and retrieves information from PDF, TXT, and Markdown documents.
- **Persistent memory:** Uses Agno MemoryManager and SQLite to store and retrieve user memories.
- **Grounded responses:** Internal-document answers use retrieved evidence and source citations.
- **Execution tracing:** Records agent participation, tool calls, retrieved chunks, execution time, and other trace information.
- **Local embeddings:** FastEmbed generates document embeddings locally without requiring a paid embedding API.

## Architecture

```mermaid
flowchart TD
    U[User Query] --> T[Agno Team]
    T -->|Coordinate Mode| D{Specialist Delegation}

    D --> R[Retriever Agent]
    D --> G[General Agent]
    D --> C[Calculator Agent]

    R --> K[Knowledge Search Tools]
    K --> DB[(DuckDB Vector Store)]

    G --> W[Mocked Web Search]

    C --> CALC[Calculator Tool]

    DOC[PDF / TXT / Markdown] --> ING[Load, Chunk and Embed]
    ING --> DB

    T <--> MEM[Agno MemoryManager]
    MEM <--> SQL[(SQLite Memory Database)]

    R --> A[Combined Answer]
    G --> A
    C --> A

    A --> TR[Execution Trace]
    TR --> OUT[CLI Output]
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Agno 3.3.5 | Agent and Team orchestration |
| OpenRouter | LLM provider |
| FastEmbed | Local document embeddings |
| DuckDB | Document and vector storage |
| SQLite | Persistent user memory |
| Pydantic | Typed data structures and validation |
| Pytest | Automated testing |

## Specialist Agents

### 1. Retriever Agent

- Searches internal knowledge-base documents.
- Uses `search_knowledge_base` and `lookup_section` tools.
- Answers using retrieved document evidence.
- Provides source citations in the format `[file > heading]`.
- Avoids inventing internal information when supporting evidence is unavailable.

### 2. General Agent

- Handles general questions and reasoning.
- Uses the mocked `search_web` tool for external-information requests.
- Does not independently access the internal knowledge base.
- Identifies mocked search results rather than presenting them as live information.

### 3. Calculator Agent

- Handles arithmetic calculations.
- Uses a dedicated calculator tool.
- Does not rely on mental arithmetic for numerical results.
- Uses a restricted expression parser instead of Python `eval`.

## Agno Team Orchestration

The application uses Agno's native `Team` implementation with:

- `TeamMode.coordinate` for specialist delegation.
- Three specialist agents: Retriever, General, and Calculator.
- Team-level instructions for task delegation and response synthesis.
- Member responses for tracking agent participation.
- A maximum iteration limit to control coordination.

The application-level `Coordinator` acts as a wrapper around the Agno Team. It handles application configuration, knowledge-base initialization, tracing, execution, and error handling.

Agent delegation and coordination are handled by Agno rather than a separately implemented routing engine.

## Persistent Memory

The application uses Agno's native memory functionality.

- `SqliteDb` provides persistent SQLite storage.
- `MemoryManager` manages user memories.
- `update_memory_on_run=True` enables automatic memory extraction after runs.
- `add_memories_to_context=True` allows stored memories to be included in subsequent interactions.
- User IDs associate memories with the relevant user.

Memory extraction is performed by Agno using the configured model. The application has verified the memory configuration and SQLite storage operations independently.

## Retrieval-Augmented Generation

The RAG pipeline consists of:

1. Document loading from the knowledge directory.
2. Text extraction and chunking.
3. Local embedding generation using FastEmbed.
4. Storage in DuckDB.
5. Similarity-based retrieval.
6. Evidence-grounded response generation by the Retriever Agent.

Unchanged documents are identified through content hashes to avoid unnecessary reprocessing.

The default retrieval configuration uses:
- Top K: 4
- Minimum similarity score: 0.55 with FastEmbed
- Relative margin: 0.12

Retrieval scores are ranking heuristics, not calibrated probabilities.

## Project Structure

```text
research-assistant/
│
├── app/
│   ├── agents/
│   │   ├── coordinator.py
│   │   ├── retriever.py
│   │   ├── general.py
│   │   └── calculator.py
│   │
│   ├── rag/
│   │   ├── chunker.py
│   │   ├── embedder.py
│   │   ├── loader.py
│   │   └── store.py
│   │
│   ├── tools/
│   │   ├── calculator.py
│   │   ├── registry.py
│   │   └── web_search.py
│   │
│   ├── config.py
│   ├── llm.py
│   ├── schemas.py
│   └── tracing.py
│
├── data/
│   ├── knowledge/
│   └── mock_search.json
│
├── eval/
│   └── dataset.json
│
├── tests/
│   ├── fake_llm.py
│   ├── test_system.py
│   ├── test_chunker.py
│   └── test_memory.py
│
├── evidence/
├── logs/
├── .env.example
├── .gitignore
├── evaluate.py
├── ingest.py
├── main.py
├── serve.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd research-assistant
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy the example environment file.

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

macOS / Linux:

```bash
cp .env.example .env
```

Configure your OpenRouter credentials and model in `.env`:

```env
OPENROUTER_API_KEY=your_api_key
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_MODEL=google/gemma-4-31b-it:free
EMBEDDER=fastembed
```

The model ID can be changed through `OPENROUTER_MODEL` when another compatible model is configured.

Do not commit `.env` or expose your API key.

### 5. Ingest documents

```bash
python ingest.py
```

### 6. Run the application

```bash
python main.py
```

The first run may download the FastEmbed model.

## Example Queries

```text
Explain recursion.

What is the refund window for annual plans?

What do 12 Team plan users pay per month?

Which encryption protects notes at rest?

(125*8)/4
```

To add documents, place PDF, TXT, or Markdown files in:

```text
data/knowledge/
```

Then run:

```bash
python ingest.py
```

## Tools

| Tool | Responsible agent | Purpose |
|---|---|---|
| `search_knowledge_base` | Retriever | Searches document chunks |
| `lookup_section` | Retriever | Retrieves a named document section |
| `calculator` | Calculator | Performs arithmetic |
| `search_web` | General | Returns mocked search results |

**Note:** Web search is currently mocked. It is not connected to a live search provider.

## Testing

Run the automated test suite:

```bash
pytest -q
```

The tests cover:

- Calculator operations and invalid expressions.
- Document ingestion and retrieval.
- Knowledge-base section lookup.
- Agent routing and participation.
- Hybrid retrieval and calculation workflows.
- Mocked web-search behavior.
- Error handling.
- Execution tracing.
- Agno memory configuration.
- SQLite memory persistence.

### Current verification

| Check | Result |
|---|---|
| Automated tests | 32 passed |
| Agno Team configuration | Verified locally |
| SQLite memory read/write | Verified locally |
| Memory extraction configuration | Verified against Agno implementation |
| Live automatic memory extraction | Not yet verified |
| OpenRouter live model compatibility | Not verified in the current test run |

The automated tests use offline mocks where appropriate and do not require live OpenRouter requests.

## Limitations and Future Improvements

- Web search currently returns mocked results.
- Live model availability depends on OpenRouter provider limits and model availability.
- Scanned PDFs require OCR before indexing.
- Retrieval does not currently use a separate reranking model.
- Citations are generated from retrieved evidence but are not independently validated.
- Automatic memory extraction still needs an end-to-end live-model test.
- The local CLI configuration is intended as a demonstration, not a production multi-user deployment.
- Future improvements include live search integration, larger evaluation datasets, reranking, citation validation, and expanded memory testing.

## Optional AgentOS Interface

The repository also contains `serve.py`, an optional AgentOS workflow entry point.

The primary supported interaction path for this project is the command-line application launched with:

```bash
python main.py
```

The optional server is not required to run the research assistant.