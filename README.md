# 🔬 Multi-Agent Research Engine

A fully autonomous, production-ready research engine powered by **5 specialized AI agents** orchestrated with **LangGraph**. Enter any topic, watch agents collaboratively research, fact-check, synthesize, critique, and format a verified report — complete with confidence scores on every claim.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   Streamlit Frontend (port 8501)             │
│          Real-time agent progress • Report viewer            │
└───────────────────────────┬─────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────┐
│                   LangGraph Orchestrator                      │
│                                                               │
│  ┌────────────┐    ┌────────────┐    ┌───────────────┐       │
│  │ 🔍 Research │───▶│✅ Fact-Check│───▶│ 📝 Synthesis  │       │
│  │   Agent    │    │   Agent    │    │    Agent      │       │
│  └────────────┘    └────────────┘    └───────┬───────┘       │
│        ▲                                      │               │
│        │  (revise, < max iterations)           ▼               │
│        │                             ┌──────────────┐         │
│        └─────────────────────────────│ 🔎 Critic    │         │
│                                      │   Agent      │         │
│                                      └──────┬───────┘         │
│                                             │ (approve)        │
│                                             ▼                  │
│                                    ┌──────────────┐           │
│                                    │ 📄 Formatter  │           │
│                                    │   Agent      │           │
│                                    └──────┬───────┘           │
└───────────────────────────────────────────┼───────────────────┘
                                            │
                            ┌───────────────▼───────────────┐
                            │   PDF / HTML / Markdown        │
                            └───────────────────────────────┘

Shared Layer: In-Memory Store (optional Redis) • structlog • Rate Limiting
```

---

## 🤖 Agent Descriptions

| Agent | Role | Key Tools |
|---|---|---|
| 🔍 **Research** | Generates queries, searches web, fetches content | Tavily API, Serper.dev fallback, content scraper |
| ✅ **Fact-Check** | Extracts claims, cross-references sources, assigns confidence 0–1 | LLM analysis of all sources |
| 📝 **Synthesis** | Writes structured markdown report with inline `[confidence: X.XX]` badges | LLM generation |
| 🔎 **Critic** | Peer-reviews for gaps, bias, logical inconsistencies; decides approve/revise | LLM evaluation |
| 📄 **Formatter** | Converts to PDF/HTML/Markdown with styled confidence badge system | WeasyPrint, Jinja2 |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- API keys:
  - `GEMINI_API_KEY` — [Google AI Studio](https://makersuite.google.com/app/apikey) (free)
  - `TAVILY_API_KEY` — [Tavily](https://app.tavily.com) (1000 free searches/month)

### 1. Clone & Configure

```bash
git clone https://github.com/yourname/research-engine.git
cd research-engine

# Set up environment
cp .env.example .env
# Edit .env and add your API keys
```

### 2. Install & Run Locally

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Launch Streamlit
streamlit run frontend/app.py
```

Open **http://localhost:8501** 🎉

### 3. Run with Docker (Recommended for PDF export)

```bash
# Build and start
cd docker
docker-compose up --build

# With Redis:
docker-compose --profile redis up --build
```

Open **http://localhost:8501** 🎉

---

## 🧪 Running Tests

```bash
# Run all tests with coverage
pytest

# Run specific test file
pytest tests/test_agents.py -v

# Skip slow integration tests
pytest -m "not slow"

# View coverage HTML report
open htmlcov/index.html
```

Expected output:
```
tests/test_agents.py  ........  PASSED
tests/test_graph.py   ......    PASSED
tests/test_tools.py   .......   PASSED
tests/test_export.py  ........  PASSED

Coverage: agents/ 82% | graph/ 78% | tools/ 85% | export/ 90%
```

---

## 📁 Project Structure

```
research-engine/
├── agents/               # 5 specialized AI agents
│   ├── base.py           # Abstract base: retry, rate-limit, logging
│   ├── research.py       # Web search + content gathering
│   ├── fact_check.py     # Claim extraction + confidence scoring
│   ├── synthesis.py      # Report generation
│   ├── critic.py         # Quality review + approve/revise decision
│   └── formatter.py      # PDF/HTML/MD output
├── graph/                # LangGraph orchestration
│   ├── state.py          # Shared TypedDict state + reducers
│   ├── nodes.py          # Node wrapper functions
│   ├── edges.py          # Conditional routing logic
│   └── workflow.py       # Graph assembly + MemorySaver
├── tools/                # Shared tool layer
│   ├── search.py         # Tavily + Serper search clients
│   ├── scraper.py        # Web scraper with paywall detection
│   └── memory_store.py   # In-memory / Redis store
├── export/               # Report export
│   ├── html_exporter.py  # Markdown → HTML (Jinja2)
│   ├── pdf_exporter.py   # HTML → PDF (WeasyPrint)
│   └── templates/        # report.html.j2
├── frontend/             # Streamlit UI
│   └── app.py
├── config/               # Pydantic settings
│   └── settings.py
├── tests/                # pytest test suite
├── docker/               # Dockerfile + docker-compose
│   ├── Dockerfile
│   └── docker-compose.yml
├── .env.example
├── requirements.txt
└── pytest.ini
```

---

## ⚙️ Configuration

All settings are via `.env` (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | — | Google Gemini API key (required) |
| `GEMINI_MODEL` | `gemini-1.5-flash` | Model name |
| `TAVILY_API_KEY` | — | Tavily search key (required) |
| `SERPER_API_KEY` | — | Serper.dev fallback (optional) |
| `MAX_ITERATIONS` | `3` | Max research→critic loop iterations |
| `SEARCH_MAX_RESULTS` | `8` | Results per query |
| `USE_REDIS` | `false` | Enable Redis state store |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

---

## 🏷️ Confidence Score System

Every factual claim in the report carries a confidence badge:

| Badge | Score | Meaning |
|---|---|---|
| 🟢 **High** | ≥ 80% | Verified by ≥2 independent authoritative sources |
| 🟡 **Medium** | 50–79% | Supported by sources but with some uncertainty |
| 🔴 **Low** | < 50% | Single source, disputed, or unverified |

Additional flags:
- `outdated` — Information is more than 2 years old
- `single_source` — Only one source found
- `limited_access` — Source was paywalled

---

## 🔧 Edge Cases Handled

| Scenario | Handling |
|---|---|
| **Conflicting sources** | Claims marked `disputed` with `conflict_note` explaining the disagreement |
| **Paywalled content** | Scraper detects paywall domains + phrases; falls back to available snippet |
| **Outdated information** | Year heuristic flags claims >2yrs old; confidence capped at 0.7 |
| **Circular references** | URL hash deduplication across all searches in a pipeline run |
| **LLM JSON parse failures** | Regex fallback extraction + graceful empty-list return |
| **API failures** | Retry with exponential backoff (3 attempts) per agent |
| **Excessive errors** | After 3 accumulated errors, pipeline skips revision loop and proceeds |
| **Rate limits** | Token-bucket rate limiter per agent, configurable RPS |

---

## 📊 Monitoring & Logging

Structured JSON logs via `structlog`:

```json
{"event": "research_agent.done", "total_sources": 12, "timestamp": "..."}
{"event": "fact_check.done", "claims": 8, "verified": 5, "disputed": 1}
{"event": "edge.revise_loop", "iteration": 2}
```

View live logs in the Streamlit sidebar's **Activity Log** expander.

---

## 🛠️ Development

```bash
# Run a quick smoke test (no API calls) 
pytest tests/test_tools.py tests/test_export.py -v

# Format code
black .
isort .

# Type check
mypy agents/ graph/ tools/
```

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Write tests for your changes
4. Submit a PR

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
