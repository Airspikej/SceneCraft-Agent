"""Node functions for the SceneCraft-Agent LangGraph.

Each node receives the full ``PipelineState`` and returns a **partial**
dict with only the keys it changed.  LangGraph merges the partial update
into the running state automatically.
"""

import json
import logging
import os
import sys
import traceback

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ---------------------------------------------------------------------------
# Paths & tools (imported lazily when needed)
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT, "outputs")
sys.path.insert(0, os.path.join(ROOT, "tools"))

logger = logging.getLogger("SceneCraft.Graph")

# LLM client (shared across nodes)
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com",
        )
    return _client


# ---------------------------------------------------------------------------
# Node: parse_prompt
# ---------------------------------------------------------------------------

PLANNING_SYSTEM_PROMPT = """\
You are a 3D Scene Planning AI. Parse the user's description into structured JSON.

Rules:
1. Identify the overall **style** (e.g. cyberpunk, medieval, minimalist).
2. Break the scene into **3-5 visually DISTINCT assets** (each a different object type).
   - Good: "neon_sign", "metal_table", "robot_bartender", "holographic_menu"
   - Bad:  "robot_body", "robot_head", "robot_arm" (all same category)
3. For each asset, write a detailed English description optimized for:
   - Image generation: include material, color, shape, and context keywords
   - 3D reconstruction: prefer "white background, centered, studio lighting"
4. Add **lighting** and **camera** hints for the final scene.
5. Output **ONLY valid JSON** — no markdown, no extra text.

JSON schema:
{
  "style": "string",
  "assets": [
    {"name": "unique_id", "prompt": "detailed image-gen prompt with white background"}
  ],
  "lighting": "description of scene lighting setup",
  "camera": "camera angle and framing description"
}
"""


def parse_prompt(state: dict) -> dict:
    """Call DeepSeek LLM to decompose the user prompt into a scene plan."""
    prompt = state.get("user_prompt", "")
    logger.info("[parse_prompt] %s", prompt[:120])

    try:
        client = _get_client()
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": PLANNING_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
        )
        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1]
            if raw.endswith("```"):
                raw = raw[:-3]
            raw = raw.strip()

        plan = json.loads(raw)
        logger.info("[parse_prompt] style=%s, assets=%d",
                    plan.get("style"), len(plan.get("assets", [])))
        return {
            "plan": plan,
            "asset_index": 0,
            "results": [],
            "error": None,
            "status": "running",
        }
    except Exception as exc:
        logger.error("[parse_prompt] failed: %s", exc)
        return {"error": str(exc), "status": "failed"}


# ---------------------------------------------------------------------------
# Node: start_asset
# ---------------------------------------------------------------------------

def start_asset(state: dict) -> dict:
    """Prepare the current asset's name and prompt from the plan."""
    plan = state.get("plan", {})
    idx = state.get("asset_index", 0)
    assets = plan.get("assets", [])

    if idx >= len(assets):
        return {}  # no more assets (shouldn't reach here normally)

    asset = assets[idx]
    logger.info("[start_asset] [%d/%d] %s", idx + 1, len(assets), asset["name"])
    return {
        "asset_name": asset["name"],
        "asset_prompt": asset["prompt"],
    }


# ---------------------------------------------------------------------------
# Node: generate_image
# ---------------------------------------------------------------------------

def generate_image(state: dict) -> dict:
    """Generate a reference image via ComfyUI (or stub fallback)."""
    from tools.image_tool import generate_image as _gen_image

    prompt = state.get("asset_prompt", "")
    use_sd = state.get("use_sd", False)
    idx = state.get("asset_index", 0)

    try:
        result = _gen_image(
            prompt=prompt,
            output_dir=OUTPUT_DIR,
            asset_index=idx,
            use_sd=use_sd,
        )
        return {"image_path": result["image_path"]}
    except Exception as exc:
        logger.warning("[generate_image] failed: %s — falling back to stub", exc)
        # Always try stub as fallback
        result = _gen_image(
            prompt=prompt,
            output_dir=OUTPUT_DIR,
            asset_index=idx,
            use_sd=False,
        )
        return {"image_path": result["image_path"]}


# ---------------------------------------------------------------------------
# Node: generate_mesh
# ---------------------------------------------------------------------------

def generate_mesh(state: dict) -> dict:
    """Generate a 3D mesh from the reference image using TripoSR."""
    from tools.mesh_tool import generate_mesh as _gen_mesh

    image_path = state.get("image_path", "")
    idx = state.get("asset_index", 0)

    if not image_path or not os.path.exists(image_path):
        logger.warning("[generate_mesh] image not found: %s", image_path)
        return {"error": f"Image not found: {image_path}"}

    try:
        result = _gen_mesh(
            image_path=image_path,
            output_dir=OUTPUT_DIR,
            asset_index=idx,
        )
        return {"mesh_path": result["mesh_path"]}
    except Exception as exc:
        logger.error("[generate_mesh] failed: %s", exc)
        return {"error": str(exc)}


# ---------------------------------------------------------------------------
# Node: finish_asset
# ---------------------------------------------------------------------------

def finish_asset(state: dict) -> dict:
    """Store the completed asset result and advance the index."""
    results = list(state.get("results", []))
    results.append({
        "name": state.get("asset_name", "unknown"),
        "image_path": state.get("image_path", ""),
        "mesh_path": state.get("mesh_path", ""),
    })
    next_idx = state.get("asset_index", 0) + 1
    logger.info("[finish_asset] stored result %d/%d",
                len(results), len(state.get("plan", {}).get("assets", [])))
    return {
        "results": results,
        "asset_index": next_idx,
    }


# ---------------------------------------------------------------------------
# Node: render_scene
# ---------------------------------------------------------------------------

def render_scene(state: dict) -> dict:
    """Render all accumulated meshes in Blender to a turntable video."""
    from tools.blender_tool import render_scene as _render

    results = state.get("results", [])
    mesh_paths = [r["mesh_path"] for r in results if r.get("mesh_path")]

    if not mesh_paths:
        logger.warning("[render_scene] no meshes to render")
        return {"render": {"video_path": ""}, "status": "completed"}

    # Pass the full scene plan so Blender adapts lighting/style/camera
    plan = state.get("plan", {})
    scene_meta = {
        "style": plan.get("style", ""),
        "lighting": plan.get("lighting", ""),
        "camera": plan.get("camera", ""),
        "assets": plan.get("assets", []),
    }

    try:
        output = _render(mesh_paths, output_dir=OUTPUT_DIR, scene_meta=scene_meta)
        logger.info("[render_scene] done: %s", output.get("video_path"))
        return {"render": output, "status": "completed"}
    except Exception as exc:
        logger.error("[render_scene] failed: %s", exc)
        return {"error": str(exc), "status": "failed"}


# ---------------------------------------------------------------------------
# Node: handle_error (terminal node for failures)
# ---------------------------------------------------------------------------

def handle_error(state: dict) -> dict:
    """Terminal node that logs the error and stops the graph."""
    logger.error("[handle_error] pipeline failed: %s", state.get("error"))
    return {"status": "failed"}
