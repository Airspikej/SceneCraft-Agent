"""
Blender Tool — Scene Rendering
===============================
Imports 3D meshes into Blender, sets up lighting & camera,
renders a turntable animation, and exports an MP4 video.

Workflow:
1. Generate a Blender scene with blender_render.py -> PNG sequence
2. Convert PNG sequence -> MP4 using imageio

Requirements:
    Blender >= 4.0 (tested with 5.1.2 Steam).
    imageio (already installed as TripoSR dependency).
"""

import logging
import os
import shutil
import subprocess
import time

logger = logging.getLogger(__name__)

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
_BLENDER_SCRIPT = os.path.join(_TOOLS_DIR, "blender_render.py")
_BLENDER_EXE = None


def _find_blender() -> str | None:
    """Locate the Blender executable."""
    global _BLENDER_EXE
    if _BLENDER_EXE is not None:
        return _BLENDER_EXE

    candidates = [
        r"D:\SteamLibrary\steamapps\common\Blender\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender\blender.exe",
        r"C:\Program Files\Blender\blender.exe",
    ]
    found = shutil.which("blender")
    if found:
        candidates.insert(0, found)

    for path in candidates:
        if os.path.exists(path):
            _BLENDER_EXE = path
            logger.info("Blender found: %s", path)
            return path

    logger.warning("Blender not found — rendering will be a no-op.")
    return None


def _frames_to_mp4(frames_dir: str, video_path: str, fps: int = 30) -> bool:
    """Convert a PNG frame sequence to MP4 using imageio.

    Returns True on success.
    """
    import imageio
    import numpy as np

    # Find all frame PNGs (sorted)
    frame_files = sorted(
        f for f in os.listdir(frames_dir)
        if f.startswith("frame_") and f.endswith(".png")
    )
    if not frame_files:
        logger.error("No frame files found in %s", frames_dir)
        return False

    logger.info("Combining %d frames into MP4 ...", len(frame_files))
    writer = imageio.get_writer(
        video_path,
        fps=fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
    )

    try:
        for fname in frame_files:
            img = imageio.v3.imread(os.path.join(frames_dir, fname))
            # Ensure RGB (drop alpha if present)
            if img.shape[-1] == 4:
                img = img[:, :, :3]
            writer.append_data(img)
    finally:
        writer.close()

    logger.info("MP4 written: %s", video_path)
    return True


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def render_scene(
    mesh_paths: list[str],
    output_dir: str = "outputs",
    scene_meta: dict | None = None,
    resolution: tuple[int, int] = (1920, 1080),
    fps: int = 30,
    turntable_frames: int = 90,
) -> dict:
    """Render a turntable animation of the given mesh(es).

    Args:
        mesh_paths: Paths to .obj or .glb mesh files.
        output_dir: Directory for the output video.
        scene_meta: Optional scene plan dict with ``style``, ``lighting``,
                    ``camera``, ``assets`` keys (from LLM parsing).
        resolution: Render resolution (width, height).
        fps: Frames per second.
        turntable_frames: Number of frames for 360-degree rotation.

    Returns:
        ``{"video_path": "<path to .mp4>"}``
    """
    logger.info("[Blender Tool] Rendering %d mesh(es) ...", len(mesh_paths))
    for p in mesh_paths:
        logger.info("   mesh: %s", p)

    blender = _find_blender()
    video_path = os.path.abspath(os.path.join(output_dir, "turntable.mp4"))

    if blender is None:
        logger.warning("Blender not available — creating placeholder.")
        os.makedirs(output_dir, exist_ok=True)
        return {"video_path": video_path}

    # Write scene meta to a temp JSON file for Blender
    meta_json_path = None
    if scene_meta:
        import json as _json
        meta_json_path = os.path.join(output_dir, "_scene_meta.json")
        with open(meta_json_path, "w") as f:
            _json.dump(scene_meta, f, ensure_ascii=False)
        logger.info("Scene meta written to %s", meta_json_path)

    # Step 1: Render PNG sequence with Blender
    cmd = [
        blender,
        "--background",
        "--python", _BLENDER_SCRIPT,
        "--",
        video_path,
    ]
    if meta_json_path:
        cmd.append(meta_json_path)
    cmd.extend(mesh_paths)

    logger.info("Running Blender (PNG sequence, ~1-3 minutes) ...")
    t0 = time.time()

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )

    elapsed = time.time() - t0
    logger.info("Blender finished in %.1fs.", elapsed)

    # Print Blender output for debugging
    if result.stdout:
        for line in result.stdout.strip().split("\n"):
            if any(kw in line for kw in ("Done!", "ERROR", "WARNING", "Rendering", "Imported")):
                logger.info("[blender] %s", line)

    if result.returncode != 0:
        logger.error("Blender exited with code %d", result.returncode)
        if result.stderr:
            for line in result.stderr.strip().split("\n")[-10:]:
                logger.error("[blender:stderr] %s", line)
        return {"video_path": video_path}

    # Step 2: Convert PNG sequence -> MP4
    frames_dir = os.path.join(output_dir, "frames")
    meta_path = os.path.join(frames_dir, "_meta.txt")

    if os.path.isdir(frames_dir):
        meta_fps = fps
        meta_frames = turntable_frames
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                for line in f:
                    if line.startswith("fps="):
                        meta_fps = int(line.split("=")[1])
                    elif line.startswith("frames="):
                        meta_frames = int(line.split("=")[1])

        ok = _frames_to_mp4(frames_dir, video_path, fps=meta_fps)
        if ok:
            size_mb = os.path.getsize(video_path) / (1024 * 1024)
            logger.info("Video ready: %s (%.1f MB, %d frames)", video_path, size_mb, meta_frames)
        else:
            logger.error("Failed to convert frames to MP4.")
    else:
        logger.error("Frames directory not found: %s", frames_dir)

    return {"video_path": video_path}


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO
    )

    parser = argparse.ArgumentParser(description="Test blender_tool standalone.")
    parser.add_argument("meshes", nargs="+", help="One or more .obj/.glb files.")
    parser.add_argument("--output-dir", default="outputs", help="Output directory.")
    args = parser.parse_args()

    result = render_scene(args.meshes, output_dir=args.output_dir)
    print("\nResult:", result)
