"""Optional 2-call live smoke test for Step 2 when GEMINI_API_KEY is exported."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from google.genai import types

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import get_runtime_paths, load_model_registry  # noqa: E402
from gemini_client import GeminiClient  # noqa: E402
from rate_limiter import ModelRateLimiter  # noqa: E402
from usage_tracker import UsageTracker, summarize_usage  # noqa: E402


def main() -> None:
    """Run a 2-call live smoke test if GEMINI_API_KEY is present, else skip cleanly."""
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        print("GEMINI_API_KEY is not set; skipping live 2-call smoke test.")
        return

    paths = get_runtime_paths()
    smoke_dir = paths.runtime_dir / "smoke_test"
    usage_file = smoke_dir / "usage.jsonl"
    rpd_file = smoke_dir / "rpd_state.json"

    registry = load_model_registry()
    limiter = ModelRateLimiter(registry, rpd_file)
    tracker = UsageTracker(usage_file, registry)
    client = GeminiClient(
        registry=registry,
        rate_limiter=limiter,
        usage_tracker=tracker,
    )

    print("1) Live plain call on Gemma 4 (31b -> 26b fallback)...")
    plain = client.generate_content(
        models=("gemma-4-31b-it", "gemma-4-26b-a4b-it"),
        contents="Reply with the single word READY.",
        purpose="smoke_test",
        run_phase="smoke",
        thinking_level="minimal",
    )
    print(
        f"   model={plain.model}, text={plain.text.strip()!r}, "
        f"tokens=(in={plain.input_tokens}, out={plain.output_tokens}, think={plain.thinking_tokens})"
    )

    print("2) Live tool-calling loop on gemini-3.5-flash-lite...")
    add_decl = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="multiply_numbers",
                description="Multiply two integers and return product.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                    },
                    "required": ["x", "y"],
                },
            )
        ]
    )
    loop_res = client.run_tool_loop(
        models=("gemini-3.5-flash-lite", "gemini-3.1-flash-lite"),
        initial_prompt="Use multiply_numbers to compute 7 * 9 and report only the integer.",
        tool_declarations=[add_decl],
        tool_handlers={"multiply_numbers": lambda x, y: {"product": x * y}},
        purpose="smoke_test",
        thinking_level="minimal",
        max_iterations=4,
    )
    print(
        f"   models_used={loop_res.models_used}, iterations={loop_res.iterations}, "
        f"tools={loop_res.tool_events}, final_text={loop_res.final_text.strip()!r}"
    )

    summary = summarize_usage(usage_file, num_requests=2)
    print(
        f"Smoke usage totals: calls={summary['totals']['calls']}, "
        f"total_tokens={summary['totals']['total_tokens']}, "
        f"actual_cost=${summary['totals']['actual_cost_usd']:.4f}"
    )


if __name__ == "__main__":
    main()
