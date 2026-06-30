"""
Blender Turntable Render Script (Multi-Asset)
==============================================
Runs INSIDE Blender's Python interpreter.

Arguments after ``--``::

    blender --background --python blender_render.py -- \\
        output.mp4 \\
        scene_meta.json \\
        mesh1.obj mesh2.obj ...

``scene_meta.json`` (optional) contains::

    {"style": "cyberpunk", "lighting": "...", "camera": "...", "assets": [...]}
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
try:
    dashdash = sys.argv.index("--")
    args = sys.argv[dashdash + 1:]
except ValueError:
    args = []

output_path = os.path.abspath(args[0]) if len(args) >= 1 else os.path.join(os.getcwd(), "turntable.mp4")

# Parse scene metadata JSON (optional second argument)
scene_meta = {}
mesh_start_idx = 1
if len(args) >= 2:
    meta_candidate = os.path.abspath(args[1])
    if os.path.exists(meta_candidate) and meta_candidate.endswith(".json"):
        with open(meta_candidate) as f:
            scene_meta = json.load(f)
        mesh_start_idx = 2

mesh_paths = [os.path.abspath(p) for p in args[mesh_start_idx:]]

# Fallback: find .obj files in cwd
if not mesh_paths:
    for f in os.listdir(os.getcwd()):
        if f.endswith(".obj"):
            mesh_paths.append(os.path.join(os.getcwd(), f))

print(f"Output: {output_path}")
print(f"Style:  {scene_meta.get('style', 'unknown')}")
print(f"Meshes ({len(mesh_paths)}):")
for p in mesh_paths:
    print(f"  {p}")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
RES_X = 1920
RES_Y = 1080
FPS = 30
TURNTABLE_FRAMES = 90
RENDER_ENGINE = "BLENDER_EEVEE"

import bpy  # noqa: E402

# ---------------------------------------------------------------------------
# Clear scene
# ---------------------------------------------------------------------------
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
for block in bpy.data.meshes:
    bpy.data.meshes.remove(block)
for block in bpy.data.materials:
    bpy.data.materials.remove(block)
print("Scene cleared.")

# ---------------------------------------------------------------------------
# Import meshes
# ---------------------------------------------------------------------------
imported = []
n = len(mesh_paths)

for i, path in enumerate(mesh_paths):
    if not os.path.exists(path):
        print(f"WARNING: {path} not found, skipping.")
        continue

    if path.endswith(".obj"):
        bpy.ops.wm.obj_import(filepath=path)
    elif path.endswith((".glb", ".gltf")):
        bpy.ops.import_scene.gltf(filepath=path)
    else:
        print(f"WARNING: unsupported format: {path}")
        continue

    obj = bpy.context.selected_objects[0]

    # Name from plan metadata if available
    asset_list = scene_meta.get("assets", [])
    if i < len(asset_list):
        obj.name = asset_list[i].get("name", f"Asset_{i}")
    else:
        obj.name = f"Asset_{i}"

    # ── Smart layout ──────────────────────────────────────
    if n == 1:
        obj.location = (0, 0, 0)
    elif n == 2:
        obj.location = ((i - 0.5) * 2.5, 0, 0)
    else:
        # Arrange in a semicircle facing the camera
        angle = math.pi * (i / (n - 1) - 0.5) if n > 1 else 0
        radius = 1.8 + n * 0.3
        obj.location = (math.sin(angle) * radius, 0, math.cos(angle) * radius * 0.3)
        obj.rotation_euler = (0, 0, angle * 0.3)

    bpy.ops.object.shade_smooth()
    imported.append(obj)
    print(f"Imported: {obj.name} at {obj.location[:]}")

if not imported:
    print("ERROR: No meshes imported.")
    sys.exit(1)

# Compute bounding-box centroid of all imported objects
cx = sum(sum(obj.bound_box[i][0] for i in range(8)) / 8 for obj in imported) / len(imported)
cy = sum(sum(obj.bound_box[i][1] for i in range(8)) / 8 for obj in imported) / len(imported)
cz = sum(sum(obj.bound_box[i][2] for i in range(8)) / 8 for obj in imported) / len(imported)

# ---------------------------------------------------------------------------
# Ground plane
# ---------------------------------------------------------------------------
lowest_z = min(
    min(obj.bound_box[i][2] for i in range(8)) for obj in imported
)
bpy.ops.mesh.primitive_plane_add(size=30, location=(cx, cy, lowest_z - 0.2))
ground = bpy.context.active_object
ground.name = "Ground"
mat = bpy.data.materials.new(name="Ground_Mat")
bsdf = mat.node_tree.nodes.get("Principled BSDF")
if bsdf:
    bsdf.inputs["Base Color"].default_value = (0.12, 0.12, 0.13, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.7
ground.data.materials.append(mat)
print(f"Ground at z={lowest_z - 0.2:.2f}")

# ---------------------------------------------------------------------------
# World / Environment (adapt to scene style)
# ---------------------------------------------------------------------------
world = bpy.data.worlds.new(name="SceneCraft_World")
bpy.context.scene.world = world
bg = world.node_tree.nodes.get("Background")
style = scene_meta.get("style", "").lower()
if bg:
    if "cyberpunk" in style:
        bg.inputs["Color"].default_value = (0.01, 0.01, 0.05, 1.0)
        bg.inputs["Strength"].default_value = 0.4
    elif "medieval" in style or "rustic" in style:
        bg.inputs["Color"].default_value = (0.05, 0.03, 0.01, 1.0)
        bg.inputs["Strength"].default_value = 0.5
    elif "minimalist" in style:
        bg.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        bg.inputs["Strength"].default_value = 1.0
    else:
        bg.inputs["Color"].default_value = (0.04, 0.04, 0.06, 1.0)
        bg.inputs["Strength"].default_value = 0.3

# ---------------------------------------------------------------------------
# 3-Point Lighting (adapt to scene lighting description)
# ---------------------------------------------------------------------------
lighting_hint = scene_meta.get("lighting", "").lower()

# Determine light colors based on style
if "neon" in lighting_hint or "cyberpunk" in style:
    key_color = (0.3, 0.7, 1.0)
    fill_color = (1.0, 0.2, 0.6)
    rim_color = (1.0, 0.9, 1.0)
elif "warm" in lighting_hint or "medieval" in style:
    key_color = (1.0, 0.8, 0.5)
    fill_color = (0.6, 0.7, 1.0)
    rim_color = (1.0, 0.9, 0.8)
else:
    key_color = (1.0, 0.95, 0.85)
    fill_color = (0.85, 0.90, 1.0)
    rim_color = (1.0, 1.0, 1.0)

# Key light
bpy.ops.object.light_add(type="AREA", location=(6, -8, 6))
key = bpy.context.active_object
key.name = "Key_Light"
key.data.energy = 600
key.data.size = 5
key.data.color = key_color

# Fill light
bpy.ops.object.light_add(type="AREA", location=(-4, -3, 3))
fill = bpy.context.active_object
fill.name = "Fill_Light"
fill.data.energy = 200
fill.data.size = 3
fill.data.color = fill_color

# Rim light
bpy.ops.object.light_add(type="AREA", location=(0, 6, 4))
rim = bpy.context.active_object
rim.name = "Rim_Light"
rim.data.energy = 350
rim.data.size = 4
rim.data.color = rim_color

print(f"Lighting: key={key_color} fill={fill_color} rim={rim_color}")

# ---------------------------------------------------------------------------
# Camera + Turntable
# ---------------------------------------------------------------------------
target_z = cz + max(
    sum(obj.bound_box[i][2] for i in range(8)) / 8 for obj in imported
) * 0.4

bpy.ops.object.empty_add(type="PLAIN_AXES", location=(cx, cy, target_z))
orbit_target = bpy.context.active_object
orbit_target.name = "OrbitTarget"

bpy.ops.object.empty_add(type="PLAIN_AXES", location=(cx, cy, cz))
orbit = bpy.context.active_object
orbit.name = "Orbit"

# Camera distance scales with number of objects
cam_dist = 7.0 + n * 1.0
bpy.ops.object.camera_add(location=(cx, cy - cam_dist, cz + 3))
camera = bpy.context.active_object
camera.name = "TurntableCamera"
camera.parent = orbit

constraint = camera.constraints.new(type="TRACK_TO")
constraint.target = orbit_target
constraint.track_axis = "TRACK_NEGATIVE_Z"
constraint.up_axis = "UP_Y"
bpy.context.scene.camera = camera

# Keyframe orbit rotation
orbit.rotation_euler = (0, 0, 0)
orbit.keyframe_insert(data_path="rotation_euler", frame=1)
orbit.rotation_euler = (0, 0, math.radians(360))
orbit.keyframe_insert(data_path="rotation_euler", frame=TURNTABLE_FRAMES)

# LINEAR interpolation for constant turntable speed
if orbit.animation_data and orbit.animation_data.action:
    curves = (getattr(orbit.animation_data.action, "fcurves", None) or
              getattr(orbit.animation_data.action, "curves", []))
    for fc in curves:
        for kf in fc.keyframe_points:
            kf.interpolation = "LINEAR"
print(f"Turntable: {TURNTABLE_FRAMES} frames, camera dist={cam_dist:.1f}")

# ---------------------------------------------------------------------------
# Render settings
# ---------------------------------------------------------------------------
frames_dir = os.path.join(os.path.dirname(output_path), "frames")
os.makedirs(frames_dir, exist_ok=True)

scene = bpy.context.scene
scene.render.engine = RENDER_ENGINE
scene.render.resolution_x = RES_X
scene.render.resolution_y = RES_Y
scene.render.resolution_percentage = 100
scene.render.fps = FPS
scene.frame_start = 1
scene.frame_end = TURNTABLE_FRAMES
scene.render.filepath = os.path.join(frames_dir, "frame_")
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"

if hasattr(scene.eevee, "taa_render_samples"):
    scene.eevee.taa_render_samples = 64
if hasattr(scene.eevee, "samples_per_pixel"):
    scene.eevee.samples_per_pixel = 64

print(f"Engine: {RENDER_ENGINE}, {RES_X}x{RES_Y}, {TURNTABLE_FRAMES} frames")

# ---------------------------------------------------------------------------
# Render!
# ---------------------------------------------------------------------------
print("Rendering PNG sequence ...")
bpy.ops.render.render(animation=True)

# Metadata for blender_tool.py
meta_path = os.path.join(frames_dir, "_meta.txt")
with open(meta_path, "w") as f:
    f.write(f"fps={FPS}\n")
    f.write(f"frames={TURNTABLE_FRAMES}\n")
    f.write(f"output={output_path}\n")
print(f"Done! {TURNTABLE_FRAMES} frames -> {frames_dir}")
