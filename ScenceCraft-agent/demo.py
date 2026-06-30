#!/usr/bin/env python
"""
Demo script — runs the full pipeline and prints a clean summary
for screen recording / GIF capture.

Usage::

    python demo.py
    python demo.py --no-stub
    python demo.py --prompt "a medieval castle with torches"

Tips for recording a Demo GIF::

    Windows:  Use ScreenToGif (free) or OBS
    macOS:    Use Kap (free) or OBS
    Linux:    Use peek or OBS
    Web:      asciinema.org (terminal recording)
"""

import argparse
import json
import sys
import time


def banner(text: str, char: str = "=") -> None:
    print(f"\n{char * 60}")
    print(f"  {text}")
    print(f"{char * 60}\n")


def main():
    parser = argparse.ArgumentParser(description="SceneCraft-Agent Demo Runner")
    parser.add_argument("--prompt", default="a cyberpunk cafe with neon lights and a robot bartender")
    parser.add_argument("--no-stub", action="store_true", help="Use ComfyUI for real images")
    args = parser.parse_args()

    # Import after arg parsing so --help is fast
    from graph.graph import run_pipeline

    banner("SceneCraft-Agent Demo", "=")
    print(f"Prompt:   {args.prompt}")
    print(f"SD Mode:  {args.no_stub}")
    print(f"LangGraph: 7 nodes, 8 edges, conditional routing")

    banner("Pipeline Running", "-")

    t0 = time.time()
    final_state = run_pipeline(args.prompt, use_sd=args.no_stub)
    elapsed = time.time() - t0

    banner("Results", "=")
    plan = final_state.get("plan", {})
    results = final_state.get("results", [])
    render = final_state.get("render", {})

    print(f"Status:  {final_state.get('status')}")
    print(f"Style:   {plan.get('style', 'N/A')}")
    print(f"Assets:  {len(results)}")
    for i, r in enumerate(results):
        print(f"  {i+1}. {r['name']:20s}  ->  {r['mesh_path']}")
    print(f"Video:   {render.get('video_path', 'N/A')}")
    print(f"Time:    {elapsed:.0f}s")

    banner("Output Files")
    import os
    for root, dirs, files in os.walk("outputs"):
        for f in sorted(files):
            path = os.path.join(root, f)
            size = os.path.getsize(path)
            if size > 1024 * 1024:
                size_str = f"{size / (1024**2):.1f} MB"
            elif size > 1024:
                size_str = f"{size / 1024:.0f} KB"
            else:
                size_str = f"{size} B"
            print(f"  {path:40s}  {size_str}")

    banner("Done! Record this terminal for your Demo GIF.", "=")


if __name__ == "__main__":
    main()
