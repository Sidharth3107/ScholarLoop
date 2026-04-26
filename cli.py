from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from rich.console import Console

from src.agent import build_agent, initial_state


def _summarize_usage(usage_list: list[dict]) -> str:
    if not usage_list:
        return "no LLM calls recorded"
    total_in = sum(u.get("input_tokens", 0) for u in usage_list)
    total_out = sum(u.get("output_tokens", 0) for u in usage_list)
    return f"calls={len(usage_list)} | input_tokens={total_in} output_tokens={total_out}"


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="ai-paper-research-agent",
        description="Run the AI Paper Research Agent on a topic and write a literature review.",
    )
    parser.add_argument("--topic", required=True, help="ML research topic to review.")
    parser.add_argument("--max-papers", type=int, default=5, help="Max papers per search iteration.")
    parser.add_argument("--max-iterations", type=int, default=3, help="Max search/evaluate iterations.")
    parser.add_argument("--output", default="review.md", help="Output file for the final review.")
    parser.add_argument("--verbose", action="store_true", help="Show every log line.")
    parser.add_argument("--api-key", default=None, help="Override GOOGLE_API_KEY.")
    args = parser.parse_args()

    if args.api_key:
        os.environ["GOOGLE_API_KEY"] = args.api_key

    if not os.environ.get("GOOGLE_API_KEY"):
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except Exception:
            pass

    if not os.environ.get("GOOGLE_API_KEY"):
        print("ERROR: GOOGLE_API_KEY not set. Use --api-key or set the environment variable.", file=sys.stderr)
        return 2

    console = Console()
    console.rule(f"[bold purple]AI Paper Research Agent[/bold purple]")
    console.print(f"[bold]Topic:[/bold] {args.topic}")
    console.print(f"[bold]Max papers/iter:[/bold] {args.max_papers}    [bold]Max iterations:[/bold] {args.max_iterations}")
    console.print()

    agent = build_agent()
    state = initial_state(
        topic=args.topic,
        max_papers=args.max_papers,
        max_iterations=args.max_iterations,
    )

    final_state: dict = {}
    seen_log_count = 0

    try:
        for step in agent.stream(state, stream_mode="values"):
            final_state = step
            log_lines = step.get("log", [])
            new_lines = log_lines[seen_log_count:]
            seen_log_count = len(log_lines)
            for line in new_lines:
                if args.verbose or line.startswith("[iter") or line.startswith("[write_review]"):
                    console.print(f"  [dim]{line}[/dim]")
    except KeyboardInterrupt:
        console.print("[red]Interrupted by user.[/red]")
        return 130
    except Exception as e:
        console.print(f"[red]Agent failed: {e}[/red]")
        return 1

    review = final_state.get("final_review") or ""
    output_path = Path(args.output)
    output_path.write_text(review, encoding="utf-8")

    console.print()
    console.rule("[bold green]Done[/bold green]")
    console.print(f"Review saved to: [bold]{output_path.resolve()}[/bold]")
    console.print(f"Papers found: {len(final_state.get('papers', []))}")
    console.print(f"Findings extracted: {len(final_state.get('findings', []))}")
    console.print(f"Iterations used: {final_state.get('iteration', 0)}")
    console.print(f"Token usage: {_summarize_usage(final_state.get('usage', []))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
