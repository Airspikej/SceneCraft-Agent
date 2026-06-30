"""
Image Tool — Reference Image Generation
========================================
Generates a 2D reference image from a text prompt.

Modes (auto-detected):
- **ComfyUI mode**: calls local ComfyUI API (requires ComfyUI running).
- **Stub mode**: keyword-match a bundled TripoSR example image (always works).

Called by the SceneCraft-Agent orchestrator (app.py).
"""

import json
import logging
import os
import time
import urllib.request
import uuid

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_TRIPOSR_EXAMPLES = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "TripoSR", "examples")
)

# ---------------------------------------------------------------------------
# Stub fallback: keyword -> TripoSR example image
# ---------------------------------------------------------------------------
KEYWORD_TO_EXAMPLE = {
    # characters / creatures
    "robot": "robot.png",
    "human": "police_woman.png",
    "person": "police_woman.png",
    "man": "police_woman.png",
    "woman": "police_woman.png",
    "police": "police_woman.png",
    "tiger": "tiger_girl.png",
    "girl": "tiger_girl.png",
    "horse": "horse.png",
    "unicorn": "unicorn.png",
    "fox": "poly_fox.png",
    "flamingo": "flamingo.png",
    # furniture / objects
    "chair": "chair.png",
    "table": "iso_house.png",
    "desk": "iso_house.png",
    "teapot": "teapot.png",
    "cup": "teapot.png",
    "hamburger": "hamburger.png",
    "food": "hamburger.png",
    "marble": "marble.png",
    "house": "iso_house.png",
    "building": "iso_house.png",
    "structure": "iso_house.png",
    # signs / lights
    "sign": "stripes.png",
    "neon": "stripes.png",
    "light": "stripes.png",
}

# Round-robin fallbacks — cycled through when no keyword matches.
# Each asset gets a different fallback image based on its index.
_FALLBACKS = [
    "robot.png",
    "teapot.png",
    "horse.png",
    "hamburger.png",
    "chair.png",
    "poly_fox.png",
    "iso_house.png",
    "flamingo.png",
    "marble.png",
]


def _pick_stub_image(prompt: str, asset_index: int = 0) -> str:
    """Pick a TripoSR example image matching *prompt*, with round-robin fallback.

    Args:
        prompt: The image-generation prompt text.
        asset_index: Used as seed for round-robin when no keyword matches,
                     so different assets get different fallback images.
    """
    prompt_lower = prompt.lower()

    # Prefer longer keyword matches first (e.g. "unicorn" before "horse")
    for keyword, filename in sorted(
        KEYWORD_TO_EXAMPLE.items(), key=lambda kv: -len(kv[0])
    ):
        if keyword in prompt_lower:
            path = os.path.join(_TRIPOSR_EXAMPLES, filename)
            if os.path.exists(path):
                logger.info("[stub] keyword '%s' -> %s", keyword, filename)
                return path

    # No keyword hit — use round-robin fallback
    fallback = _FALLBACKS[asset_index % len(_FALLBACKS)]
    path = os.path.join(_TRIPOSR_EXAMPLES, fallback)
    logger.info("[stub] no keyword match for asset %d, fallback[%d] -> %s",
                asset_index, asset_index % len(_FALLBACKS), fallback)
    return path


# ---------------------------------------------------------------------------
# ComfyUI API client
# ---------------------------------------------------------------------------

# Default ComfyUI workflow — a minimal SD 1.5 / SDXL txt2img pipeline.
# The actual checkpoint name is auto-detected or can be configured.
_COMFYUI_WORKFLOW = {
    "3": {
        "class_type": "KSampler",
        "inputs": {
            "seed": 0,
            "steps": 20,
            "cfg": 7.5,
            "sampler_name": "euler",
            "scheduler": "normal",
            "denoise": 1,
            "model": ["4", 0],
            "positive": ["6", 0],
            "negative": ["7", 0],
            "latent_image": ["5", 0],
        },
    },
    "4": {
        "class_type": "CheckpointLoaderSimple",
        "inputs": {"ckpt_name": "v1-5-pruned-emaonly.safetensors"},
    },
    "5": {
        "class_type": "EmptyLatentImage",
        "inputs": {"width": 512, "height": 512, "batch_size": 1},
    },
    "6": {
        "class_type": "CLIPTextEncode",
        "inputs": {
            "text": "PLACEHOLDER_POSITIVE",
            "clip": ["4", 1],
        },
    },
    "7": {
        "class_type": "CLIPTextEncode",
        "inputs": {
            "text": "blurry, low quality, distorted, bad anatomy, watermark, text",
            "clip": ["4", 1],
        },
    },
    "8": {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
    },
    "9": {
        "class_type": "SaveImage",
        "inputs": {"filename_prefix": "scenecraft", "images": ["8", 0]},
    },
}


class ComfyUIClient:
    """Minimal client for ComfyUI's REST API.

    Usage::

        client = ComfyUIClient("http://127.0.0.1:8188")
        if client.ping():
            image_path = client.generate("a robot", "outputs/0/input.png")
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8188", timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _req(self, path: str, data: dict | None = None) -> dict:
        url = f"{self.base_url}{path}"
        body = json.dumps(data).encode() if data else None
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())

    def ping(self) -> bool:
        """Check whether ComfyUI is reachable."""
        try:
            self._req("/system_stats")
            return True
        except Exception:
            return False

    def generate(
        self,
        prompt: str,
        output_path: str,
        checkpoint: str = "v1-5-pruned-emaonly.safetensors",
        width: int = 512,
        height: int = 512,
        steps: int = 20,
    ) -> str | None:
        """Submit a txt2img job, poll until done, save to *output_path*.

        Returns *output_path* on success, ``None`` on failure.
        """
        # Build workflow with the user's prompt
        workflow = json.loads(json.dumps(_COMFYUI_WORKFLOW))  # deep copy
        workflow["4"]["inputs"]["ckpt_name"] = checkpoint
        workflow["5"]["inputs"]["width"] = width
        workflow["5"]["inputs"]["height"] = height
        workflow["3"]["inputs"]["steps"] = steps
        workflow["6"]["inputs"]["text"] = (
            f"{prompt}, white background, studio lighting, "
            f"centered full-body view, highly detailed, product photo"
        )
        workflow["3"]["inputs"]["seed"] = int(time.time() * 1000) % (2**31)

        # Submit
        logger.info("[comfyui] submitting prompt: %s", prompt[:100])
        result = self._req("/prompt", {"prompt": workflow})
        prompt_id = result.get("prompt_id")
        if not prompt_id:
            logger.error("[comfyui] no prompt_id in response: %s", result)
            return None

        # Poll
        logger.info("[comfyui] waiting for result (prompt_id=%s) ...", prompt_id)
        start = time.time()
        while time.time() - start < self.timeout:
            try:
                history = self._req(f"/history/{prompt_id}")
                if prompt_id in history:
                    outputs = history[prompt_id]["outputs"]
                    # Find the SaveImage node output
                    for node_id, node_output in outputs.items():
                        images = node_output.get("images", [])
                        if images:
                            img_info = images[0]
                            img_url = (
                                f"{self.base_url}/view"
                                f"?filename={img_info['filename']}"
                                f"&subfolder={img_info.get('subfolder', '')}"
                                f"&type={img_info.get('type', 'output')}"
                            )
                            # Download
                            logger.info("[comfyui] downloading result ...")
                            urllib.request.urlretrieve(img_url, output_path)
                            logger.info("[comfyui] saved to %s", output_path)
                            return os.path.abspath(output_path)
                    break
            except Exception as exc:
                logger.debug("[comfyui] poll error: %s", exc)
            time.sleep(1.0)

        logger.error("[comfyui] timed out waiting for prompt %s", prompt_id)
        return None


# ---------------------------------------------------------------------------
# Singleton ComfyUI client
# ---------------------------------------------------------------------------
_comfyui = None
_comfyui_checked = False
_comfyui_available = False


def _get_comfyui() -> ComfyUIClient | None:
    global _comfyui, _comfyui_checked, _comfyui_available
    if not _comfyui_checked:
        _comfyui = ComfyUIClient()
        _comfyui_available = _comfyui.ping()
        _comfyui_checked = True
        if _comfyui_available:
            logger.info("[comfyui] connected to %s", _comfyui.base_url)
        else:
            logger.info("[comfyui] not reachable — will use stub mode.")
    return _comfyui if _comfyui_available else None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_image(
    prompt: str,
    output_dir: str = "outputs",
    asset_index: int = 0,
    use_sd: bool = True,
) -> dict:
    """Generate (or stub) a reference image for the given prompt.

    Args:
        prompt: Text description of the desired asset.
        output_dir: Root output directory.
        asset_index: Sub-folder index for this asset.
        use_sd: If True, try ComfyUI first; fall back to stub on failure.
                If False, use stub immediately.

    Returns:
        ``{"image_path": "<absolute path to image file>"}``
    """
    logger.info("[Image Tool] prompt: %s", prompt[:100])

    # --- try ComfyUI ---
    if use_sd:
        comfy = _get_comfyui()
        if comfy is not None:
            os.makedirs(os.path.join(output_dir, str(asset_index)), exist_ok=True)
            out = os.path.join(output_dir, str(asset_index), "input.png")
            try:
                result = comfy.generate(prompt, out)
                if result:
                    return {"image_path": result}
            except Exception as exc:
                logger.warning("[comfyui] generation failed: %s — falling back.", exc)

    # --- stub fallback ---
    path = _pick_stub_image(prompt, asset_index=asset_index)
    return {"image_path": path}


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO
    )

    parser = argparse.ArgumentParser(description="Test image_tool standalone.")
    parser.add_argument("prompt", help="Image generation prompt.")
    parser.add_argument(
        "--no-sd", action="store_true", help="Force stub mode (skip ComfyUI)."
    )
    parser.add_argument("--output-dir", default="outputs", help="Output directory.")
    args = parser.parse_args()

    result = generate_image(
        args.prompt,
        output_dir=args.output_dir,
        use_sd=not args.no_sd,
    )
    print("\nResult:", result)
