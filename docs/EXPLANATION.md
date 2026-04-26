# AI Paper Research Agent — How It Works

This document explains the project in plain English. The code itself is intentionally comment-free; all the *why* lives here. Read this top to bottom and you should be able to look at any file and know what it is doing and why it exists.

---

## 1. What is this project?

You give it a research topic ("transformer attention mechanisms"). It produces a structured literature review.

In between, it does this on its own:

1. Searches arXiv for relevant papers.
2. Reads each paper's abstract and extracts a structured set of findings.
3. Looks at the findings as a whole and judges, "is this enough? what is missing?"
4. If something important is missing, it builds a more targeted search query and **goes back to step 1**.
5. When coverage looks good (or the iteration cap is hit), it writes the final review.

The thing that makes this an "agentic AI" project, not just a script, is **step 4**. The model itself — not your code — decides when to stop. Your code only enforces the safety caps.

That decision-then-loop pattern is the agentic part. Everything else is plumbing around it.

---

## 2. The big picture

The agent is a small state machine:

```
START
  |
  v
search_papers ----> extract_findings ----> evaluate_completeness
                                                  |
                                            should_loop?
                                            /         \
                                  "continue"           "finish"
                                       |                  |
                                 search_papers       write_review
                                  (next iter)             |
                                                          v
                                                         END
```

Read it as a flowchart that the AI walks through, where the AI itself decides which arrow to follow at the diamond.

`should_loop` returns `"continue"` only when **all** of these are true:

- We haven't hit `max_iterations` (default 3 — the hard safety cap).
- The model said `should_continue: true`.
- The model gave us a `refined_query` we haven't already used.
- The most recent search actually returned at least one new paper.

If any of these fails, we stop and write the review. This is what keeps the loop bounded — the model has freedom *within* the cage we built around it.

---

## 3. File tour

We'll walk through the files in roughly the order data flows through them.

### `src/config.py` — settings and API key

**Purpose.** One source of truth for: Google API key, Gemini model IDs, iteration caps, paper caps, token budgets, arXiv rate-limit settings.

**What it does.** Builds a `Settings` object using `pydantic-settings`. The API key resolver walks three sources in order: Streamlit secrets (so the deployed app works), the `GOOGLE_API_KEY` environment variable (so the CLI works), then a `.env` file (so local development works without polluting your shell).

**Why separated this way.** Hard-coding a model ID or an iteration count inside a node means you change behavior by editing the node. Centralizing here means you change behavior by editing `config.py` (or by passing overrides through `initial_state`).

**Key decision.** `pydantic-settings` over a hand-rolled config because it gives free `.env` loading, type validation, and override semantics for nothing. Gemini 2.5 Flash is used for all three steps because it is on the free tier (~1,500 requests/day) and supports structured JSON output natively. The free tier caps `gemini-2.5-flash` at 5 requests per minute, which is why `src/llm_retry.py` enforces a client-side throttle at exactly that rate (configurable via `Settings.requests_per_minute`).

---

### `src/state.py` — the data flowing through the loop

**Purpose.** Defines the shape of what every node reads and writes.

**What it does.**

- `Paper`, `Finding`, `EvaluationResult` are **Pydantic** models. They're validated, serializable, and their JSON Schema is used directly when we tell Gemini what shape to return.
- `AgentState` is a **TypedDict**. LangGraph's reducers want a plain dict for the top-level state container; the Pydantic models live inside it.

The fields with `Annotated[list, operator.add]` (e.g., `papers`, `findings`, `log`, `usage`) are **accumulating** fields. When a node returns `{"papers": [new_paper]}`, LangGraph appends rather than overwrites. Fields without that annotation overwrite.

**Why separated this way.** Putting state in its own file lets every node import `AgentState` without circular imports, and gives a single place to read what the system "knows" at any point.

**Key decision.** TypedDict, not a dataclass or Pydantic model, because LangGraph's checkpointing and reducer machinery is built around plain dicts. Mixing model types here creates serialization headaches we don't need.

---

### `src/tools/arxiv_client.py` — the only outside-world dependency

**Purpose.** Wrap the `arxiv` Python library so the rest of the code doesn't need to know about it.

**What it does.** `search_arxiv(query, max_results)` returns a list of `Paper` objects, with abstracts cleaned of arXiv's whitespace pollution and dedup-by-arxiv-id within the result set.

**Why separated this way.** If we ever want to add Semantic Scholar or CrossRef as a second source, this is the only file that has to change shape — the nodes don't care where papers come from.

**Key decision.** Set `delay_seconds=3` on the arxiv `Client` because that's the rate limit arXiv asks for. Going faster gets you rate-limited; this is the "polite citizen" setting.

---

### `src/prompts.py` — the agent's intelligence

**Purpose.** Three system prompts as plain string constants.

**What it does.** Each prompt is a long string with:

- A clear **role** ("you are a meticulous ML research assistant").
- A **rubric** the model can use to make decisions consistently.
- Worked **examples** so the model knows what good output looks like.
- Hard **constraints** ("return a single JSON object," "do not invent benchmark numbers").

The three prompts:

| Prompt | Used by | What it does |
|---|---|---|
| `EXTRACTION_SYSTEM` | `extract_findings` | Reads one paper, returns a structured `Finding`. |
| `EVALUATION_SYSTEM` | `evaluate_completeness` | Looks at all findings so far, decides if coverage is enough. **This is the agentic decision.** |
| `WRITING_SYSTEM` | `write_review` | Synthesizes findings into a polished Markdown literature review. |

**Why separated this way.** Prompts are the part of an LLM system that changes most often as you tune behavior. Putting them in their own file means you can iterate on prompts without grepping through node logic. It also makes them easy to read end-to-end, which matters because prompt design is mostly about reading and editing prose.

**Key decisions.**

- **JSON Schema structured output.** We pass `response_schema=Finding` (a Pydantic model) and `response_mime_type="application/json"` to Gemini. The SDK validates the response against the schema and returns a parsed Pydantic instance via `response.parsed`. This is structurally stronger than asking the model to "return JSON" and parsing it with `json.loads` — Gemini enforces the schema on the model side.
- **Pydantic validation as a second guard.** Even with schema enforcement, we run the parsed object through Pydantic in the node (e.g., `Finding(**data)` for the dict path). This catches semantically invalid values like a `coverage_score` of 2.0 — Pydantic's `ge=0.0, le=1.0` constraint catches it.
- **Static prompts only.** We never interpolate `datetime.now()` or a UUID into these strings. The user-specific data (the topic, the papers) goes in the *user* message, not the system prompt.

---

### `src/nodes/search.py` — turn topic (or refined query) into papers

**Purpose.** First node in the loop on every iteration.

**What it does.**

1. Decides which query to use: the original `topic` on iteration 0, or the `refined_query` set by the evaluator on iterations >= 1.
2. Calls `search_arxiv` with that query.
3. Dedups against papers already in state (same arxiv_id from a previous iteration).
4. Returns the new papers and a count of how many were new.

The new-papers count (`last_search_new_count`) feeds into `should_loop`'s decision later — if a search returns zero new papers, we don't want to loop again on that same search.

**Why separated this way.** This is the only node that talks to arXiv. Keeping that boundary clean makes it easy to mock in tests and to swap the source later.

---

### `src/nodes/extract.py` — turn each paper into a structured finding

**Purpose.** Read paper abstracts, return structured findings.

**What it does.** For each paper not already extracted:

1. Builds a user message with the topic and the paper's title + abstract.
2. Calls Gemini 2.5 Flash with the extraction system prompt and `response_schema=Finding`.
3. Reads `response.parsed` — Gemini returns the Pydantic instance directly.
4. If parsing fails (rare with schema enforcement), retries once. If it fails again, skips that paper with a log line. The loop keeps moving — one bad paper doesn't crash the run.

**Why separated this way.** The extract step is the one that scales linearly with paper count. Isolating it makes the iteration cost easy to reason about (`max_papers_per_iteration * extraction_cost`).

**Key decision.** **Gemini 2.5 Flash on the free tier.** This step is the most call-heavy (one call per paper per iteration). The free tier caps requests at 5/minute, which `src/llm_retry.py` paces automatically — so a 5-paper iteration will burst through the first 5 calls and then wait ~60 seconds before continuing.

---

### `src/nodes/evaluate.py` — the agentic decision

**Purpose.** Look at all findings so far and decide whether to keep searching.

**What it does.**

1. Builds a user message containing the topic, iteration count, prior queries, and a compact summary of every finding so far.
2. Calls Gemini 2.5 Flash with the evaluation system prompt and `response_schema=EvaluationResult`.
3. Reads `response.parsed` for an `EvaluationResult` (coverage score, gaps, refined query, should_continue, reasoning).
4. If parsing fails, defaults to `should_continue=False` so the agent can't get stuck.
5. Increments `iteration` (this is where the iteration counter advances).
6. Returns the evaluation, which `should_loop` will read in the next step.

**Why separated this way.** This is where the "agent" earns its name. Everything else is mechanical; this one node is where the model is actually making a judgment call. Giving it its own file makes that visible.

**Key decisions.**

- **Pass *only* the findings, not the full abstracts.** The evaluation prompt is reasoning over structured summaries, not raw text. This keeps the request small and means coverage decisions are based on what was extracted, not on what could have been extracted (forcing the extraction step to actually do its job).
- **Track `previous_queries` in state.** The evaluation prompt is told "do not repeat these queries." Without that constraint, the model can drift back to the original topic and the agent loops fruitlessly.

---

### `src/nodes/write_review.py` — synthesize the final review

**Purpose.** Turn all the structured findings into a polished Markdown document.

**What it does.**

1. Joins findings with their corresponding papers (so we have titles, authors, URLs for the references section).
2. Builds a long user message containing the topic and one structured block per paper.
3. Calls Gemini 2.5 Flash with the writing system prompt — no schema, just free-form Markdown.
4. Returns the text.

**Why separated this way.** The writing task is qualitatively different from the others. It's generative prose, not structured extraction. Different prompt, different validation strategy (visual + the structural sections in the system prompt) — its own file.

**Key decision.** No schema for this call. Free-form generation gives the model room to compose long-form prose. The structure is enforced by the system prompt's required sections, not by a JSON schema.

---

### `src/agent.py` — wire it all together

**Purpose.** Build the LangGraph state machine and define the conditional edge.

**What it does.**

- `should_loop(state)` is the decision function the conditional edge uses. It returns `"continue"` or `"finish"` based on the four safety conditions described in §2.
- `build_agent()` adds each node, connects them with edges, attaches `should_loop` as a conditional edge after `evaluate_completeness`, and compiles the graph.
- `initial_state(topic, ...)` is a constructor for the starting state. It has sensible defaults that come from `Settings`.

**Why separated this way.** The graph topology is one concept. The nodes are another. Keeping them apart means you can change the loop structure (e.g., add a "skeptic" node) without touching node implementations.

**Key decision.** All four safety conditions in `should_loop` are checked **even though the LLM already returned `should_continue`**. The model's decision is necessary but not sufficient — we never trust it to enforce its own iteration cap. This is a common pattern in agentic systems: model freedom inside a hard-coded cage.

---

### `cli.py` — terminal interface

**Purpose.** Run the agent from the command line.

**What it does.**

1. Parses arguments (`--topic`, `--max-papers`, `--max-iterations`, `--output`, `--verbose`).
2. Loads the API key from CLI arg, env, or `.env`.
3. Builds the agent and the initial state.
4. Streams over `agent.stream(state, stream_mode="values")` — this gives us each node's updated state, so we can print log lines as they happen.
5. Writes the final review to disk and prints a summary including token usage.

**Why separated this way.** A CLI is a thin shell over the agent. Keeping it thin (no business logic) means anything you can do in the CLI you can also do in the Streamlit UI, and they share the same engine.

---

### `app.py` — Streamlit web UI

**Purpose.** Run the agent from a browser. Same engine, different surface.

**What it does.**

- Sidebar: API key input (password-masked), max papers slider, max iterations slider.
- Main: topic text area, Run button.
- On click: runs the agent inside an `st.status` block, writing each new log line live, then renders the review with `st.markdown`, exposes a download button, and shows expanders with papers, evaluation history, and token usage.

**Key decisions.**

- `@st.cache_resource` on `get_compiled_agent()` so the LangGraph compile happens once per process, not on every Streamlit rerun.
- API key resolution order: sidebar input → Streamlit secret → environment variable. This makes the same code work locally, in production on Streamlit Cloud, and during development with a `.env` file.
- Sync `agent.stream()` instead of async — Streamlit and asyncio fight each other; sync just works.

---

### `tests/`

**Purpose.** Verify every piece works without spending money on real API calls.

**What it does.**

- `conftest.py` — shared fixtures and helpers. The `make_structured_response` and `make_text_response` helpers build SimpleNamespace objects that mimic the Gemini SDK response shape (`response.parsed`, `response.text`, `response.usage_metadata`).
- `test_arxiv.py` — mocked tests that stub `arxiv.Client`, plus one `@pytest.mark.integration` live test (skipped by default).
- `test_extract.py` — mocks `genai.Client`, verifies happy path, retry-then-skip, deduplication, and usage tracking.
- `test_evaluate.py` — mocks Gemini, verifies continue/finish decisions and graceful fallback on bad output.
- `test_write_review.py` — mocks Gemini, verifies the markdown structure and the empty-findings short-circuit.
- `test_agent.py` — end-to-end run with both arXiv and Gemini mocked. Walks two iterations and confirms `should_loop` behaves correctly under all four safety conditions.

By default `pytest` skips integration tests (see `pytest.ini`). Run them with `pytest -m integration` when you have an API key configured and are willing to make real arXiv requests.

**Why separated this way.** Mocked tests give you the green-on-every-commit feedback loop. The integration test is gated so CI stays fast and free.

---

## 4. Data flow walkthrough

Let's trace one full run. Topic: `"vision transformers"`, with `max_papers=5, max_iterations=3`.

**Step 1 — initial state.** `iteration=0`, `papers=[]`, `findings=[]`, `previous_queries=[]`, `last_search_new_count=1` (set to 1 so should_loop's "no new papers" check doesn't fire pre-search).

**Step 2 — `search_papers` (iteration 0).** Uses `topic="vision transformers"`. arXiv returns 5 papers. None overlap with prior state (it's empty). Returns `papers: [5 papers]`, `current_query: "vision transformers"`, `previous_queries: ["vision transformers"]`, `last_search_new_count: 5`.

**Step 3 — `extract_findings`.** For each of the 5 papers, calls Gemini with the extraction prompt. Gets back 5 `Finding` objects (assume one paper has a malformed response that fails twice; we end with 4 findings and a log line about the skip). Returns `findings: [4 findings]`.

**Step 4 — `evaluate_completeness`.** Builds a summary of the 4 findings. Calls Gemini with the evaluation prompt. Model returns: `coverage_score: 0.6, gaps: ["No efficiency-focused papers"], refined_query: "efficient vision transformer", should_continue: true`. Iteration becomes 1.

**Step 5 — `should_loop`.** Checks: iter (1) < max (3) ✓; should_continue ✓; refined_query "efficient vision transformer" not in previous_queries ✓; last_search_new_count (5) > 0 ✓. Returns `"continue"`.

**Step 6 — `search_papers` (iteration 1).** Uses `refined_query="efficient vision transformer"`. arXiv returns 5 papers. 1 overlaps with iteration 0; 4 are new. Returns `papers: [4 new papers]`, `current_query: "efficient vision transformer"`, `previous_queries: ["vision transformers", "efficient vision transformer"]` (accumulating), `last_search_new_count: 4`.

**Step 7 — `extract_findings`.** Extracts 4 new findings. Now we have 8 findings total in state.

**Step 8 — `evaluate_completeness`.** With 8 findings to look at, the model returns: `coverage_score: 0.85, gaps: [], should_continue: false`. Iteration becomes 2.

**Step 9 — `should_loop`.** `should_continue` is false → returns `"finish"`.

**Step 10 — `write_review`.** Calls Gemini with all 8 findings. Returns ~1200 words of structured Markdown. Stored in `state["final_review"]`.

**Step 11 — END.** The CLI writes the review to disk; the Streamlit UI renders it.

The whole run typically uses 10-15 LLM calls and finishes in 30-60 seconds.

---

## 5. Why these design choices?

**Why LangGraph over a hand-written while-loop?** A while-loop can absolutely solve this — but every change (adding a checkpoint, swapping in a streaming UI, replaying a run, visualizing the graph) becomes work. LangGraph gives you all of that for free, and the explicit state-machine shape forces you to think clearly about what node owns what mutation. For a "real" agent, that clarity pays for itself.

**Why TypedDict for state, not a Pydantic model?** LangGraph's reducers (the `Annotated[list, operator.add]` thing) operate on plain dicts. Putting a Pydantic model at the top level means manual conversion at every node boundary. The Pydantic models go *inside* the dict — best of both worlds: validation where it matters (the LLM-returned objects), simplicity where it matters (the state envelope).

**Why JSON Schema structured output?** Two layers of guarantee. Gemini's `response_schema` enforces the right *shape* on the model side — the API will not return a response that violates the schema. Pydantic then validates the values (score in [0,1], required fields present, etc.). If we relied on "please return JSON" with parsing afterwards, we'd need retry logic for parse errors, and we'd still have no guarantee the values made sense.

**Why a hard `max_iterations` cap?** Because the alternative is "trust the model to know when to stop," and that fails about 5% of the time in ways that waste your free-tier quota or just spin forever. A safety cap is a primitive of every agentic system. If your agent has unbounded autonomy, your wallet (or your daily quota) has unbounded liability.

**Why Gemini 2.5 Flash for everything?** It's free, fast, supports structured JSON output natively, and the prose quality is good enough for graduate-level writing. Splitting models (e.g., a smaller model for extract and a larger one for writing) makes more sense on paid APIs where there's a real cost difference. On the free tier, simplicity wins.

**Why arXiv only?** It's free, has no API key, and dominates ML coverage. Adding Semantic Scholar (which has citation counts) is the obvious next step, but every additional source means more deduplication, more rate-limit handling, and more places things can break. Ship one source first; add more later if needed.

---

## 6. How to extend

A few directions, in order of effort:

- **Add Semantic Scholar.** Create `src/tools/semantic_scholar.py` that returns the same `Paper` shape. Modify `search_papers` to call both and merge with dedup. The rest of the agent doesn't change.

- **Read full PDFs, not just abstracts.** Add a step inside `extract_findings` that downloads the PDF (use `pypdf`), grabs the introduction and conclusion sections, and includes them in the user message. Cost goes up, finding quality goes way up.

- **Add a "skeptic" node.** After `extract_findings`, add a node that re-reads each finding and flags overstatements. Pass that flag list into the writing prompt. This is a common multi-agent pattern.

- **Persist runs.** Use LangGraph's checkpoint backend (e.g., SQLite) so a crashed run can be resumed. Streamlit Cloud's free tier won't keep state across cold starts, but a local CLI run can save progress.

- **Cache search results.** A topic search on arXiv often returns similar papers across runs. A simple `arxiv_id → Paper` cache (sqlite or just a JSON file) saves time on repeated topics.

---

## 7. Common pitfalls

- **arXiv rate limit.** The library defaults to 3 seconds between requests. Don't override it.
- **Empty abstracts.** A handful of arXiv papers have abstracts in non-Latin scripts or essentially empty. The extraction step's retry-then-skip pattern handles these.
- **Streamlit cold starts.** On the free Streamlit Cloud tier, the app sleeps after inactivity. The first request after sleep takes 30 seconds while the container warms.
- **Gemini free-tier rate limits.** The free tier on `gemini-2.5-flash` allows 5 requests per minute and ~1,500 requests per day. A typical run uses 10-15 calls, so you'd have to run the agent ~100+ times in a day to hit the daily cap. The per-minute cap is handled in two layers: `src/llm_retry.py` proactively throttles outbound calls to stay at 5/min, and if a 429 still slips through it waits for the server-suggested `retryDelay` and retries up to 4 times.
- **API key required even though Gemini is free.** "Free" still means you need an account and an API key. Get one at [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey) — no credit card required.
- **Model IDs.** We use `gemini-2.5-flash` for both fast steps and writing. Free-tier model availability and limits vary by Google account/region — for example, `gemini-2.0-flash` is unavailable on free tier in some accounts (limit shown as 0), so we default to `gemini-2.5-flash` which is more universally accessible. If you have higher quotas, you can edit `Settings.requests_per_minute` in `src/config.py`.

---

## 8. The one-line summary

The agent has freedom to decide whether it has enough research, but it lives inside a cage of safety caps, dedup guards, and validation. That's the whole pattern, and it's reusable for any agentic system: **autonomy where it matters, hard-coded constraints where it doesn't.**
