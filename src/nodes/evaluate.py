from __future__ import annotations

from google import genai
from google.genai import types

from src.config import get_settings
from src.llm_retry import call_with_retry
from src.prompts import EVALUATION_SYSTEM
from src.state import AgentState, EvaluationResult, Finding


def _summarize_findings(findings: list[Finding]) -> str:
    if not findings:
        return "(no findings yet)"

    parts: list[str] = []
    for f in findings:
        results_str = "; ".join(f.key_results) if f.key_results else "n/a"
        limitations_str = "; ".join(f.limitations) if f.limitations else "n/a"
        parts.append(
            f"- arXiv:{f.arxiv_id}\n"
            f"  problem: {f.problem}\n"
            f"  method: {f.method}\n"
            f"  results: {results_str}\n"
            f"  limitations: {limitations_str}\n"
            f"  relevance: {f.relevance_to_topic}"
        )
    return "\n".join(parts)


def _build_user_message(state: AgentState) -> str:
    findings_str = _summarize_findings(state.get("findings", []))
    previous_queries = state.get("previous_queries", [])
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 3)

    queries_str = "\n".join(f"- {q}" for q in previous_queries) if previous_queries else "(none yet)"

    return (
        f"User research topic: {state['topic']}\n\n"
        f"Iteration: {iteration + 1} of {max_iterations}\n\n"
        f"Previous arXiv queries used (do not repeat verbatim):\n{queries_str}\n\n"
        f"Findings extracted so far ({len(state.get('findings', []))} papers):\n{findings_str}\n\n"
        f"Return a JSON object with your evaluation."
    )


def _usage_dict(response) -> dict:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return {"node": "evaluate", "input_tokens": 0, "output_tokens": 0,
                "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    return {
        "node": "evaluate",
        "input_tokens": getattr(meta, "prompt_token_count", 0) or 0,
        "output_tokens": getattr(meta, "candidates_token_count", 0) or 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": getattr(meta, "cached_content_token_count", 0) or 0,
    }


def _coerce_evaluation(parsed_obj) -> EvaluationResult | None:
    if parsed_obj is None:
        return None
    if isinstance(parsed_obj, EvaluationResult):
        return parsed_obj
    if isinstance(parsed_obj, dict):
        try:
            return EvaluationResult(**parsed_obj)
        except Exception:
            return None
    return None


def evaluate_completeness(state: AgentState) -> dict:
    settings = get_settings()
    client = genai.Client(api_key=settings.google_api_key)

    user_message = _build_user_message(state)

    config = types.GenerateContentConfig(
        system_instruction=EVALUATION_SYSTEM,
        response_mime_type="application/json",
        response_schema=EvaluationResult,
        max_output_tokens=settings.evaluation_max_tokens,
    )

    response = call_with_retry(lambda: client.models.generate_content(
        model=settings.fast_model,
        contents=user_message,
        config=config,
    ))

    evaluation = _coerce_evaluation(getattr(response, "parsed", None))

    if evaluation is None:
        evaluation = EvaluationResult(
            coverage_score=1.0,
            gaps=[],
            refined_query=None,
            should_continue=False,
            reasoning="Evaluator failed to return valid output; defaulting to finish to avoid infinite loop.",
        )

    new_iteration = state.get("iteration", 0) + 1

    log_line = (
        f"[iter {state.get('iteration', 0)}] eval: score={evaluation.coverage_score:.2f}, "
        f"continue={evaluation.should_continue}, gaps={len(evaluation.gaps)}"
    )

    return {
        "evaluation": evaluation,
        "evaluation_history": [evaluation],
        "iteration": new_iteration,
        "refined_query": evaluation.refined_query,
        "log": [log_line],
        "usage": [_usage_dict(response)],
    }
