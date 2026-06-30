"""
LangGraph StateGraph — SceneCraft-Agent Pipeline
=================================================

Graph topology::

    START
      │
      ▼
  [parse_prompt] ──(error)──▶ END
      │ (ok)
      ▼
  [start_asset] ◄─────────────────────┐
      │                               │
      ▼                               │
  [generate_image]                    │
      │                               │
      ▼                               │
  [generate_mesh]                     │
      │                               │
      ▼                               │
  [finish_asset] ──(more assets)──────┘
      │ (done)
      ▼
  [render_scene]
      │
      ▼
     END

Built with LangGraph 1.x StateGraph.
"""

import logging
import os
import sys

from langgraph.graph import END, StateGraph

# Make sibling modules importable
_GRAPH_DIR = os.path.dirname(os.path.abspath(__file__))
if _GRAPH_DIR not in sys.path:
    sys.path.insert(0, os.path.dirname(_GRAPH_DIR))

from graph.nodes import (  # noqa: E402  (late import after path setup)
    finish_asset,
    generate_image,
    generate_mesh,
    handle_error,
    parse_prompt,
    render_scene,
    start_asset,
)
from graph.state import PipelineState  # noqa: E402

logger = logging.getLogger("SceneCraft.Graph")


# ---------------------------------------------------------------------------
# Routing helpers (called by conditional edges)
# ---------------------------------------------------------------------------

def _after_parse(state: PipelineState) -> str:
    """Route after parse_prompt: go to start_asset or end on error."""
    if state.get("error") or state.get("status") == "failed":
        logger.warning("parse_prompt failed, ending graph.")
        return "handle_error"
    return "start_asset"


def _after_finish(state: PipelineState) -> str:
    """Route after finish_asset: loop back or proceed to render."""
    plan = state.get("plan", {})
    total = len(plan.get("assets", []))
    current = state.get("asset_index", 0)

    if state.get("error"):
        return "handle_error"

    if current < total:
        logger.info("[router] asset %d/%d done, next asset", current, total)
        return "start_asset"

    logger.info("[router] all %d assets done, rendering scene", total)
    return "render_scene"


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """Create and compile the SceneCraft-Agent StateGraph.

    Returns a compiled graph ready for ``.invoke()`` or ``.stream()``.
    """
    builder = StateGraph(PipelineState)

    # ── nodes ───────────────────────────────────────────────
    builder.add_node("parse_prompt", parse_prompt)
    builder.add_node("start_asset", start_asset)
    builder.add_node("generate_image", generate_image)
    builder.add_node("generate_mesh", generate_mesh)
    builder.add_node("finish_asset", finish_asset)
    builder.add_node("render_scene", render_scene)
    builder.add_node("handle_error", handle_error)

    # ── edges ───────────────────────────────────────────────
    builder.set_entry_point("parse_prompt")

    # parse → next asset or error
    builder.add_conditional_edges(
        "parse_prompt",
        _after_parse,
        {"start_asset": "start_asset", "handle_error": "handle_error"},
    )

    # linear chain for each asset
    builder.add_edge("start_asset", "generate_image")
    builder.add_edge("generate_image", "generate_mesh")
    builder.add_edge("generate_mesh", "finish_asset")

    # finish → loop or render
    builder.add_conditional_edges(
        "finish_asset",
        _after_finish,
        {
            "start_asset": "start_asset",
            "render_scene": "render_scene",
            "handle_error": "handle_error",
        },
    )

    # terminal
    builder.add_edge("render_scene", END)
    builder.add_edge("handle_error", END)

    logger.info("Graph compiled: %d nodes, %d edges",
                7, 8)
    return builder.compile()


# ---------------------------------------------------------------------------
# Convenience runner
# ---------------------------------------------------------------------------

def run_pipeline(user_prompt: str, use_sd: bool = False) -> dict:
    """Run the full pipeline from a natural-language prompt.

    Args:
        user_prompt: e.g. "a cyberpunk robot with glowing eyes"
        use_sd: Enable ComfyUI Stable Diffusion image generation.

    Returns:
        Final ``PipelineState`` dict with ``plan``, ``results``, ``render``.
    """
    graph = build_graph()

    initial_state: PipelineState = {
        "user_prompt": user_prompt,
        "use_sd": use_sd,
        "asset_index": 0,
        "results": [],
        "status": "running",
    }

    logger.info("=== Pipeline START ===")
    logger.info("Prompt: %s", user_prompt)
    logger.info("SD mode: %s", use_sd)

    final_state = graph.invoke(initial_state)

    logger.info("=== Pipeline END (status=%s) ===", final_state.get("status"))
    return final_state
