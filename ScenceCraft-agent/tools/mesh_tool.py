"""
Mesh Tool — TripoSR Integration
================================
Converts a 2D image into a 3D mesh (.obj / .glb) using TripoSR.

Called by the SceneCraft-Agent orchestrator (app.py) as part of the
multi-step pipeline:  Prompt → Image → **Mesh** → Blender Render
"""

import os
import sys
import logging

# Make TripoSR importable from the sibling directory
_TRIPOSR_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "TripoSR")
)
if _TRIPOSR_ROOT not in sys.path:
    sys.path.insert(0, _TRIPOSR_ROOT)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy-loaded singleton — the model is heavy (~1 GB), so we load it once
# and reuse it across calls.
# ---------------------------------------------------------------------------
_inference = None


def _get_inference(device: str = "cuda:0") -> "TripoSRInference":
    """Return the cached TripoSRInference instance, creating it on first call."""
    global _inference
    if _inference is None:
        from tsr.inference import TripoSRInference

        logger.info("🔧 Loading TripoSR model (first call) ...")
        _inference = TripoSRInference(
            pretrained_model_name_or_path="stabilityai/TripoSR",
            device=device,
            chunk_size=8192,
            mc_resolution=256,
        )
        logger.info("✅ TripoSR model ready.")
    return _inference


# ---------------------------------------------------------------------------
# Public API — matches the signature expected by app.py and registry.py
# ---------------------------------------------------------------------------

def generate_mesh(
    image_path: str,
    output_dir: str = "outputs",
    model_save_format: str = "obj",
    device: str = "cuda:0",
    asset_index: int = 0,
) -> dict:
    """Run TripoSR inference on *image_path* and return the mesh path.

    Args:
        image_path: Path to a preprocessed RGB image (or an original image
                    — background removal is handled inside TripoSR).
        output_dir: Where to write ``<index>/mesh.obj``.
        model_save_format: ``"obj"`` or ``"glb"``.
        device: PyTorch device string.
        asset_index: Sub-folder index (incremented per asset by the caller).

    Returns:
        ``{"mesh_path": "<absolute path to mesh file>"}``
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    logger.info("📐 [Mesh Tool] generating mesh from %s", image_path)

    inference = _get_inference(device)
    mesh_path = inference.image_to_mesh(
        image_path=image_path,
        output_dir=output_dir,
        model_save_format=model_save_format,
        asset_index=asset_index,
    )

    logger.info("✅ [Mesh Tool] mesh saved to %s", mesh_path)
    return {"mesh_path": mesh_path}


# ---------------------------------------------------------------------------
# Quick self-test (run directly:  python tools/mesh_tool.py <image>)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO
    )
    import argparse

    parser = argparse.ArgumentParser(description="Test mesh_tool standalone.")
    parser.add_argument("image", help="Path to input image.")
    parser.add_argument(
        "--output-dir", default="outputs", help="Output directory (default: outputs)."
    )
    parser.add_argument(
        "--format", default="obj", choices=["obj", "glb"], help="Mesh format."
    )
    args = parser.parse_args()

    result = generate_mesh(args.image, output_dir=args.output_dir, model_save_format=args.format)
    print("\nResult:", result)
