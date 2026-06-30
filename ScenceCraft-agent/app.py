"""
SceneCraft-Agent — LLM-driven 3D Asset & Scene Generation Pipeline
====================================================================

Powered by **LangGraph** — a state-machine orchestrator that manages the
full pipeline: Prompt → Parse → Image Gen → Mesh Gen → Blender Render.

Usage::

    python app.py                                           # stub mode (fast)
    python app.py --no-stub                                 # real SD images
    python app.py --prompt "a cyberpunk robot" --graph      # show graph
"""

import json
import logging
import os
import sys

# ---------------------------------------------------------------------------
# Paths & env
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("SceneCraft")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="SceneCraft-Agent — LLM-driven 3D Scene Generation Pipeline"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="a cyberpunk robot with metal body and glowing eyes",
        help="Natural-language scene description.",
    )
    parser.add_argument(
        "--no-stub",
        action="store_true",
        help="Use ComfyUI for real Stable Diffusion image generation.",
    )
    parser.add_argument(
        "--graph",
        action="store_true",
        help="Print the LangGraph Mermaid diagram and exit.",
    )
    args = parser.parse_args()

    # ── Graph visualization ──────────────────────────────────
    if args.graph:
        from graph.graph import build_graph
        g = build_graph()
        print("\nLangGraph Mermaid Diagram:\n")
        print(g.get_graph().draw_mermaid())
        return

    # ── Run pipeline ──────────────────────────────────────────
    from graph.graph import run_pipeline

    print("\n" + "=" * 60)
    print("  SceneCraft-Agent (LangGraph)")
    print(f"  Prompt:  {args.prompt}")
    print(f"  SD Mode: {args.no_stub}")
    print("=" * 60)

    final_state = run_pipeline(args.prompt, use_sd=args.no_stub)

    # ── Summary ───────────────────────────────────────────────
    plan = final_state.get("plan", {})
    results = final_state.get("results", [])
    render = final_state.get("render", {})

    print("\n" + "=" * 60)
    print("  Pipeline Complete")
    print(f"  Status: {final_state.get('status')}")
    print(f"  Assets: {len(results)}")
    if render.get("video_path"):
        print(f"  Video:  {render['video_path']}")
    print("=" * 60)

    summary = {
        "plan": plan,
        "assets": results,
        "render": render,
        "status": final_state.get("status"),
    }
    print("\n" + json.dumps(summary, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
