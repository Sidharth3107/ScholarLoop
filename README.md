# AI Paper Research Agent

An agentic AI system that takes a machine-learning topic, autonomously searches arXiv, extracts structured findings, decides on its own whether it has enough research, loops back for more if it doesn't, and writes a structured literature review.

The "agentic" part is the loop: the LLM itself decides when research is complete.

Built with [LangGraph](https://langchain-ai.github.io/langgraph/), [Google Gemini](https://ai.google.dev/) (free tier), the [arxiv](https://pypi.org/project/arxiv/) Python library, and [Streamlit](https://streamlit.io/). **Runs entirely on free tiers — no credit card required.**

> Read [`docs/EXPLANATION.md`](docs/EXPLANATION.md) for a full plain-English walkthrough of every file and design decision.

---

## What it does

Give it a topic:

```
transformer attention mechanisms
```

It produces a structured literature review covering Introduction, Methodologies Surveyed, Key Results & Comparisons, Limitations & Open Problems, Synthesis, and References — with inline arXiv citations.

In between, it:

1. Searches arXiv.
2. Extracts structured findings from each paper using Gemini 2.5 Flash (free tier; the agent automatically paces calls to stay within the 5 req/min free quota).
3. Evaluates coverage. If gaps exist, refines the search and goes back to step 1.
4. Stops when coverage is sufficient OR after `max_iterations`.
5. Writes the final review with Gemini 2.5 Flash.

---

## Quickstart

### 1. Clone and install

```bash
git clone <your-repo-url>
cd "Agentic AI Project 1"
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Get a free Gemini API key

1. Go to [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)
2. Sign in with any Google account
3. Click "Create API key" → "Create API key in new project"
4. Copy the key (starts with `AIza...`)

The free tier on `gemini-2.5-flash` allows 5 requests/minute and ~1,500 requests/day. The agent automatically paces calls to stay within the per-minute cap, so a typical 3-paper, 2-iteration run takes about 2-3 minutes (most of which is waiting on the rate limiter). **No credit card required.**

Then either:

- Create `.env` in the project root: `GOOGLE_API_KEY=AIza...`
- Or export it: `export GOOGLE_API_KEY=AIza...` (Windows PowerShell: `$env:GOOGLE_API_KEY="AIza..."`)
- Or pass `--api-key` to the CLI / paste it into the Streamlit sidebar.

### 3. Run the CLI

```bash
python cli.py --topic "transformer attention mechanisms" --max-papers 5 --max-iterations 3 --output review.md
```

You'll see live progress lines as the agent searches, extracts, evaluates, and writes. The final review is saved to `review.md`.

### 4. Run the Streamlit web UI

```bash
streamlit run app.py
```

Open the URL it prints (usually http://localhost:8501). Enter a topic, click Run, watch live progress, download the review.

---

## Tests

```bash
pytest                          # all unit tests with mocked LLM (fast, free)
pytest -m integration           # one live arXiv test (no API key needed)
pytest -v --tb=short            # verbose
```

Unit tests do not call the real Gemini API. They mock both arXiv and Gemini.

---

## Deploy to Streamlit Cloud (free)

1. Push this project to a public GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click "New app" → select your repo → main file: `app.py`.
4. In Advanced settings → Secrets, add:

   ```toml
   GOOGLE_API_KEY = "AIza..."
   ```

5. Deploy. First boot takes 3-5 minutes (installs dependencies). Subsequent visits are fast.

The app sleeps on the free tier after inactivity, so the first hit after a quiet period takes ~30s to wake. The whole stack — Streamlit Cloud + Gemini API — is genuinely free.

---

## Configuration

Defaults live in `src/config.py` and can be overridden via:

| Setting | Default | Override |
|---|---|---|
| `GOOGLE_API_KEY` | (none) | `.env`, env var, or `st.secrets` |
| Max papers per iteration | 5 | `--max-papers` (CLI) or sidebar slider |
| Max iterations | 3 | `--max-iterations` (CLI) or sidebar slider |
| Fast model (extract + evaluate) | `gemini-2.5-flash` | edit `Settings.fast_model` |
| Writing model | `gemini-2.5-flash` | edit `Settings.writing_model` |

---

## Project structure

```
.
├── src/
│   ├── config.py             # settings + API key resolver
│   ├── state.py              # AgentState + Paper/Finding/EvaluationResult
│   ├── prompts.py            # extraction/evaluation/writing system prompts
│   ├── agent.py              # LangGraph state machine + should_loop edge
│   ├── nodes/
│   │   ├── search.py         # arXiv search + dedup
│   │   ├── extract.py        # Gemini finding extraction (structured JSON)
│   │   ├── evaluate.py       # Gemini coverage evaluation (the agentic decision)
│   │   └── write_review.py   # Gemini markdown synthesis
│   └── tools/arxiv_client.py # arxiv library wrapper
├── tests/                    # unit tests with mocked LLM
├── docs/EXPLANATION.md       # full plain-English walkthrough
├── app.py                    # Streamlit web UI
├── cli.py                    # CLI entry point
├── requirements.txt
└── runtime.txt               # python-3.12 for Streamlit Cloud
```

---

## How it works (one paragraph)

The agent is a LangGraph state machine: `search_papers → extract_findings → evaluate_completeness → (loop back to search OR write_review)`. The conditional edge after `evaluate_completeness` calls `should_loop`, which returns "continue" only if four safety conditions all hold (iteration cap, model said continue, refined query is fresh, last search returned new papers). This bounds the LLM's autonomy without removing it.

For the full breakdown of every file, the data flow, and the design decisions, read [`docs/EXPLANATION.md`](docs/EXPLANATION.md).

---

## License

MIT.
