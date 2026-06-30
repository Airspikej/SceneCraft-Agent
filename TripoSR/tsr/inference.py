"""
TripoSR Inference Wrapper
=========================
Encapsulates the full TripoSR pipeline (image → 3D mesh) into a
reusable class so the SceneCraft-Agent can call it as a tool.

Usage:
    from tsr.inference import TripoSRInference

    infer = TripoSRInference(device="cuda:0")
    mesh_path = infer.image_to_mesh("input.png", "outputs/")
    # → "outputs/0/mesh.obj"
"""

import logging
import os
import time

import numpy as np
import rembg
import torch
from PIL import Image

from .system import TSR
from .utils import remove_background, resize_foreground

logger = logging.getLogger(__name__)


class TripoSRInference:
    """Singleton-style wrapper around the TripoSR model.

    Loads the model once on init and exposes a single ``image_to_mesh``
    method that mirrors the original run.py pipeline.
    """

    def __init__(
        self,
        pretrained_model_name_or_path: str = "stabilityai/TripoSR",
        device: str = "cuda:0",
        chunk_size: int = 8192,
        mc_resolution: int = 256,
        foreground_ratio: float = 0.85,
    ):
        if not torch.cuda.is_available():
            device = "cpu"
            logger.warning("CUDA not available — falling back to CPU.")

        self.device = device
        self.chunk_size = chunk_size
        self.mc_resolution = mc_resolution
        self.foreground_ratio = foreground_ratio
        self.pretrained_model_name_or_path = pretrained_model_name_or_path

        logger.info("Loading TripoSR model from %s ...", pretrained_model_name_or_path)
        self.model = TSR.from_pretrained(
            pretrained_model_name_or_path,
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        self.model.renderer.set_chunk_size(chunk_size)
        self.model.to(device)
        logger.info("TripoSR model loaded on %s.", device)

        # rembg session is reused across calls
        self._rembg_session = rembg.new_session()

    def preprocess_image(
        self, image_path: str, output_dir: str, asset_index: int = 0
    ) -> str:
        """Remove background, resize foreground, save preprocessed image.

        Returns the path to the saved preprocessed image.
        """
        input_image = Image.open(image_path)
        image = remove_background(input_image, self._rembg_session)
        image = resize_foreground(image, self.foreground_ratio)

        # Convert to the grey-background format TripoSR expects
        image_arr = np.array(image).astype(np.float32) / 255.0
        image_arr = (
            image_arr[:, :, :3] * image_arr[:, :, 3:4]
            + (1 - image_arr[:, :, 3:4]) * 0.5
        )
        image = Image.fromarray((image_arr * 255.0).astype(np.uint8))

        asset_dir = os.path.join(output_dir, str(asset_index))
        os.makedirs(asset_dir, exist_ok=True)
        saved_path = os.path.join(asset_dir, "input.png")
        image.save(saved_path)
        logger.info("Preprocessed image saved to %s", saved_path)
        return saved_path

    def image_to_mesh(
        self,
        image_path: str,
        output_dir: str = "outputs",
        model_save_format: str = "obj",
        asset_index: int = 0,
    ) -> str:
        """Full pipeline: image → preprocess → TripoSR → mesh export.

        Args:
            image_path: Path to the input RGB/RGBA image.
            output_dir: Root directory for outputs.
            model_save_format: ``"obj"`` or ``"glb"``.
            asset_index: Sub-folder index under output_dir (allows multiple assets).

        Returns:
            Absolute path to the exported mesh file.
        """
        t0 = time.time()

        # 1. Preprocess
        preprocessed = self.preprocess_image(image_path, output_dir, asset_index)
        image = Image.open(preprocessed)

        # 2. Run TripoSR
        logger.info("Running TripoSR forward pass ...")
        with torch.no_grad():
            scene_codes = self.model([image], device=self.device)
        logger.info("TripoSR forward pass done (%.1fs).", time.time() - t0)

        # 3. Extract mesh via marching cubes
        logger.info("Extracting mesh (resolution=%d) ...", self.mc_resolution)
        meshes = self.model.extract_mesh(
            scene_codes,
            has_vertex_color=True,
            resolution=self.mc_resolution,
        )
        logger.info("Mesh extracted (%.1fs).", time.time() - t0)

        # 4. Export
        asset_dir = os.path.join(output_dir, str(asset_index))
        os.makedirs(asset_dir, exist_ok=True)
        mesh_path = os.path.join(asset_dir, f"mesh.{model_save_format}")
        meshes[0].export(mesh_path)
        logger.info("Mesh exported to %s (total %.1fs).", mesh_path, time.time() - t0)

        return os.path.abspath(mesh_path)
