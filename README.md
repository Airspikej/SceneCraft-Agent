# 🏗️ SceneCraft-Agent

> **LLM-driven 3D Asset & Scene Generation Pipeline**
>
> AI Agent · Multimodal · 3D AIGC · Tool Calling

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2-purple)](https://langchain.com/langgraph)
[![Blender](https://img.shields.io/badge/Blender-5.1-orange)](https://blender.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 🎯 What is SceneCraft-Agent?

A **LangGraph-powered AI Agent** that transforms natural language descriptions into fully rendered 3D scenes — automatically.

```
"a cyberpunk cafe with neon lights, metal tables, and a robot bartender"
                                    │
                                    ▼
                          🎬 turntable.mp4
```

No manual modeling. No scene setup. **Just describe it.**

---

## 🏛️ Architecture

```mermaid
graph TD
    subgraph "User Input"
        A["💬 Natural Language Prompt"]
    end

    subgraph "LangGraph Agent (State Machine)"
        B["🧠 parse_prompt<br/>DeepSeek LLM"]
        C["🎨 generate_image<br/>ComfyUI SD 1.5 / Stub"]
        D["📐 generate_mesh<br/>TripoSR"]
        E["🎬 render_scene<br/>Blender 5.1"]
    end

    subgraph "External Tools"
        F["ComfyUI Server<br/>GPU: RTX 4070"]
        G["TripoSR Model<br/>Image → 3D Mesh"]
        H["Blender EEVEE<br/>Turntable Render"]
    end

    subgraph "Output"
        I["🗂️ mesh.obj"]
        J["🎥 turntable.mp4"]
        K["📊 scene_meta.json"]
    end

    A --> B
    B -->|loop per asset| C
    C --> D
    D -->|next asset or| E
    C -.->|API| F
    D -.->|inference| G
    E -.->|subprocess| H
    E --> I
    E --> J
    E --> K

    style A fill:#f9f,stroke:#333
    style B fill:#bbf,stroke:#333
    style C fill:#bfb,stroke:#333
    style D fill:#fbf,stroke:#333
    style E fill:#fbb,stroke:#333
    style I fill:#ddd,stroke:#333
    style J fill:#ddd,stroke:#333
    style K fill:#ddd,stroke:#333
```

### LangGraph State Machine

```mermaid
graph TD
    START([START]) --> parse_prompt

    parse_prompt["🧠 parse_prompt"] -->|ok| start_asset
    parse_prompt -->|error| handle_error

    subgraph "Asset Loop"
        start_asset["🏷️ start_asset"] --> generate_image
        generate_image["🎨 generate_image"] --> generate_mesh
        generate_mesh["📐 generate_mesh"] --> finish_asset
        finish_asset["✅ finish_asset"]
    end

    finish_asset -->|more assets| start_asset
    finish_asset -->|all done| render_scene
    finish_asset -->|error| handle_error

    render_scene["🎬 render_scene"] --> END([END])
    handle_error["❌ handle_error"] --> END

    style START fill:#f9f,stroke:#333
    style END fill:#f9f,stroke:#333
    style parse_prompt fill:#bbf,stroke:#333
    style start_asset fill:#bfb,stroke:#333
    style generate_image fill:#bfb,stroke:#333
    style generate_mesh fill:#fbf,stroke:#333
    style finish_asset fill:#bfb,stroke:#333
    style render_scene fill:#fbb,stroke:#333
    style handle_error fill:#f00,stroke:#333,color:#fff
```

---

## 🚀 Quick Start

### Prerequisites

| Component | Version | Purpose |
|-----------|---------|---------|
| Python | 3.10+ | Agent runtime |
| Blender | 5.1+ | 3D rendering |
| ComfyUI | latest | Image generation (optional) |
| CUDA GPU | ≥8 GB VRAM | SD image generation |

### 1. Clone & Setup

```bash
git clone https://github.com/yourusername/SceneCraft-Agent.git
cd SceneCraft-Agent

# Create conda environment (recommended)
conda create -n scenecraft python=3.10 -y
conda activate scenecraft

# Install agent dependencies
cd ScenceCraft-agent
pip install -r requirements.txt
```

### 2. Install TripoSR

```bash
cd ../TripoSR
pip install -r requirements.txt
pip install ./torchmcubes   # compile marching cubes extension
```

### 3. Install ComfyUI (Optional — for real image generation)

```bash
cd ..
git clone https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI
python -m venv venv
venv/Scripts/pip install -r requirements.txt

# Download SD 1.5 checkpoint
venv/Scripts/python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('runwayml/stable-diffusion-v1-5',
    'v1-5-pruned-emaonly.safetensors',
    local_dir='models/checkpoints')
"
```

### 4. Run!

```bash
# Terminal 1: Start ComfyUI
cd ComfyUI && venv/Scripts/python main.py --port 8188

# Terminal 2: Run the Agent
cd ScenceCraft-agent

# Stub mode (no GPU needed)
python app.py --prompt "a cyberpunk cafe with neon lights"

# Real image generation (ComfyUI required)
python app.py --no-stub --prompt "a cyberpunk robot with glowing eyes"

# Show LangGraph structure
python app.py --graph
```

---

## 📂 Project Structure

```
SceneCraft-Agent/
├── ScenceCraft-agent/           # Main agent application
│   ├── app.py                   # CLI entry point
│   ├── graph/                   # LangGraph state machine
│   │   ├── __init__.py
│   │   ├── state.py             # PipelineState definition
│   │   ├── nodes.py             # 7 node functions
│   │   └── graph.py             # StateGraph builder + routing
│   ├── tools/                   # External tool wrappers
│   │   ├── image_tool.py        # ComfyUI API / stub images
│   │   ├── mesh_tool.py         # TripoSR inference
│   │   ├── blender_tool.py      # Blender subprocess + MP4
│   │   ├── blender_render.py    # Blender internal script
│   │   └── registry.py          # Tool registry
│   ├── outputs/                 # Generated assets (gitignored)
│   └── .env                     # API keys (gitignored)
│
├── TripoSR/                     # 3D reconstruction model
│   ├── tsr/                     # Model source
│   │   ├── system.py            # TSR model class
│   │   ├── inference.py         # Reusable inference wrapper
│   │   └── utils.py             # Image preprocessing
│   ├── run.py                   # Standalone CLI
│   └── torchmcubes/             # Marching cubes extension
│
├── ComfyUI/                     # Image generation server (gitignored)
├── README.md
└── .gitignore
```

---

## 🔧 Pipeline Stages

| # | Stage | Tool | Input → Output | Time (GPU) |
|---|-------|------|----------------|------------|
| 1 | **Parse** | DeepSeek LLM | NL prompt → `{style, assets[], lighting, camera}` | ~2s |
| 2 | **Image Gen** | ComfyUI SD 1.5 | Text prompt → `input.png` (512×512) | ~3s |
| 3 | **Mesh Gen** | TripoSR | `input.png` → `mesh.obj` | ~30s (CPU) |
| 4 | **Render** | Blender EEVEE | `mesh.obj` × N → `turntable.mp4` (1080p, 3s) | ~70s |

**Total: ~3.5 minutes** for a 4-asset scene on CPU + RTX 4070.

---

## 🎮 Agent Capabilities

### Multi-Asset Scene Composition

The LLM decomposes a scene description into **3-5 visually distinct assets**, each with its own reference image and 3D mesh:

```
"a cyberpunk cafe with neon lights, metal tables, and a robot bartender"

  → neon_sign       (stripes.png      → mesh_0.obj)
  → metal_table     (iso_house.png    → mesh_1.obj)
  → robot_bartender (robot.png        → mesh_2.obj)
  → holographic_menu (stripes.png     → mesh_3.obj)

  All 4 meshes arranged in Blender with cyberpunk neon lighting
```

### Style-Adaptive Rendering

The `style` field from LLM parsing flows through LangGraph → Blender, adapting:
- **World background** color (dark blue for cyberpunk, warm for medieval)
- **Light colors** (cyan/pink for cyberpunk, amber for medieval)
- **Camera distance** (auto-scaled by mesh count)

### Error Resilience

- Image gen fails → automatic **stub fallback** with round-robin images
- Mesh gen fails → asset is **skipped**, pipeline continues
- Blender unavailable → clean **placeholder** + warning

---

## 📊 LangGraph Visualization

Run `python app.py --graph` to see the Mermaid diagram of the state machine:

```
START → parse_prompt → [Asset Loop] → render_scene → END
                          │
                          ├─ start_asset
                          ├─ generate_image
                          ├─ generate_mesh
                          └─ finish_asset → (loop or exit)
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Agent Framework | **LangGraph 1.2** (StateGraph + conditional edges) |
| LLM | **DeepSeek** (via OpenAI-compatible API) |
| Image Generation | **ComfyUI** + **Stable Diffusion 1.5** |
| 3D Reconstruction | **TripoSR** (Transformer-based single-view reconstruction) |
| 3D Rendering | **Blender 5.1** (EEVEE engine, headless mode) |
| Video Encoding | **imageio** + FFMPEG (libx264) |
| GPU | NVIDIA GeForce RTX 4070 Laptop (8 GB VRAM) |

---

## 📝 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- [TripoSR](https://github.com/VAST-AI-Research/TripoSR) — 3D reconstruction model
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) — Stable Diffusion workflow engine
- [LangGraph](https://github.com/langchain-ai/langgraph) — Agent state machine framework
- [Blender](https://www.blender.org/) — Open-source 3D creation suite
