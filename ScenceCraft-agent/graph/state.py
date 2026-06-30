"""Pipeline state definition for the SceneCraft-Agent LangGraph."""

from typing import Annotated, Optional, TypedDict


class PipelineState(TypedDict, total=False):
    """State carried through every node of the pipeline graph.

    ``total=False`` means all keys are optional — each node only
    touches the fields it cares about and LangGraph merges the rest.
    """

    # ── inputs ──────────────────────────────────────────────
    user_prompt: str          # raw NL description from the user
    use_sd: bool              # True = ComfyUI, False = stub images

    # ── plan (set by parse_prompt) ──────────────────────────
    plan: Optional[dict]      # LLM-parsed scene plan {style, assets, lighting, camera}

    # ── per-asset iteration ─────────────────────────────────
    asset_index: int          # which asset we are processing (0-based)
    asset_name: str           # current asset name
    asset_prompt: str         # current image-gen prompt
    image_path: str           # path to current generated/stub image
    mesh_path: str            # path to current TripoSR mesh
    results: list[dict]       # accumulated [{name, image_path, mesh_path}, ...]

    # ── render ──────────────────────────────────────────────
    render: Optional[dict]    # {"video_path": "..."}

    # ── flow control ────────────────────────────────────────
    error: Optional[str]      # last non-fatal error message
    status: str               # "running" | "completed" | "failed"
