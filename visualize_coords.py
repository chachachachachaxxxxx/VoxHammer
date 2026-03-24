"""
3D voxel coordinate visualization (Web UI with Plotly).

Usage:
  # 1. Run edit with debug flag (Ctrl+C after npy files are saved)
  VOXHAMMER_DEBUG_COORDS=1 python batch_step3_edit.py ...

  # 2. Visualize coords (opens web UI on port 8765)
  python visualize_coords.py --debug_dir /path/to/debug_coords

  # 3. Custom port
  python visualize_coords.py --debug_dir /path/to/debug_coords --port 9000
"""

import os
import argparse
import functools
import http.server
import threading
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots



def load_coords(debug_dir):
    files = {
        "src":           "coords_src.npy",
        "delete":        "coords_delete.npy",
        "preserve_fix":  "coords_preserve_1d.npy",
        "preserve_bug":  "coords_preserve_elementwise.npy",
    }
    data = {}
    for key, fname in files.items():
        path = os.path.join(debug_dir, fname)
        if os.path.exists(path):
            data[key] = np.load(path)
            print(f"  {fname}: {len(data[key])} voxels")
        else:
            print(f"  {fname}: NOT FOUND")
    return data


def _scatter(coords, color, name, opacity=0.6, size=2):
    if len(coords) == 0:
        return go.Scatter3d(x=[], y=[], z=[], mode="markers", name=f"{name} (0)")
    return go.Scatter3d(
        x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
        mode="markers", name=f"{name} ({len(coords)})",
        marker=dict(size=size, color=color, opacity=opacity),
    )


AXIS = dict(range=[0, 63], title_font=dict(size=10))
SCENE = dict(xaxis=AXIS, yaxis=AXIS, zaxis=AXIS, aspectmode="cube")


def build_overview(data):
    fig = make_subplots(
        rows=2, cols=2, subplot_titles=[
            "All Source Voxels", "Delete Region",
            "Preserved [fixed]", "Preserved [original bug]",
        ],
        specs=[[{"type": "scatter3d"}, {"type": "scatter3d"}],
               [{"type": "scatter3d"}, {"type": "scatter3d"}]],
        horizontal_spacing=0.02, vertical_spacing=0.06,
    )

    layers = [
        [(1, 1, "src",          "steelblue",  "src",            0.5, 2)],
        [(1, 2, "src",          "lightgray",  "src (bg)",       0.15, 1.5),
         (1, 2, "delete",       "crimson",    "delete",         0.5, 2)],
        [(2, 1, "delete",       "crimson",    "delete",         0.4, 2),
         (2, 1, "preserve_fix", "limegreen",  "preserve (fix)", 0.8, 3)],
        [(2, 2, "delete",       "crimson",    "delete",         0.4, 2),
         (2, 2, "preserve_bug", "darkorange", "preserve (bug)", 0.8, 3)],
    ]

    for group in layers:
        for row, col, key, color, name, opacity, size in group:
            if key in data:
                fig.add_trace(
                    _scatter(data[key], color, name, opacity, size),
                    row=row, col=col,
                )

    for i in range(1, 5):
        fig.update_layout(**{f"scene{i}": SCENE})

    fig.update_layout(
        title="VoxHammer Voxel Coordinates (torch.isin bug analysis)",
        height=900, width=1200, showlegend=True,
        legend=dict(x=1.02, y=1, font=dict(size=10)),
    )
    return fig


def build_comparison(data):
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=[
            f"[Fixed] preserve ({len(data.get('preserve_fix', []))} voxels)",
            f"[Original Bug] preserve ({len(data.get('preserve_bug', []))} voxels)",
        ],
        specs=[[{"type": "scatter3d"}, {"type": "scatter3d"}]],
        horizontal_spacing=0.02,
    )

    for col, pkey, pcolor, pname in [
        (1, "preserve_fix", "limegreen",  "preserve (fix)"),
        (2, "preserve_bug", "darkorange", "preserve (bug)"),
    ]:
        if "src" in data:
            fig.add_trace(_scatter(data["src"], "lightgray", "src", 0.1, 1.5), row=1, col=col)
        if "delete" in data:
            fig.add_trace(_scatter(data["delete"], "crimson", "delete", 0.3, 2), row=1, col=col)
        if pkey in data:
            fig.add_trace(_scatter(data[pkey], pcolor, pname, 0.8, 3), row=1, col=col)

    fig.update_layout(scene1=SCENE, scene2=SCENE,
                      title="Fixed vs Original Bug: Preserved Coords",
                      height=550, width=1200)
    return fig


def build_index_html(data):
    overview = build_overview(data)
    comparison = build_comparison(data)

    overview_div = overview.to_html(full_html=False, include_plotlyjs=False)
    comparison_div = comparison.to_html(full_html=False, include_plotlyjs=False)

    fix_n = len(data.get("preserve_fix", []))
    bug_n = len(data.get("preserve_bug", []))
    if "preserve_fix" in data and "preserve_bug" in data:
        fix_set = set(map(tuple, data["preserve_fix"].tolist()))
        bug_set = set(map(tuple, data["preserve_bug"].tolist()))
        falsely_deleted = len(fix_set - bug_set)
    else:
        falsely_deleted = "N/A"

    return f"""<!DOCTYPE html>
<html><head>
<meta charset="utf-8">
<title>VoxHammer Coord Visualizer</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 0; background: #f5f5f5; }}
  .header {{ background: #1a1a2e; color: #fff; padding: 20px 32px; }}
  .header h1 {{ margin: 0 0 8px 0; font-size: 22px; }}
  .stats {{ display: flex; gap: 24px; flex-wrap: wrap; }}
  .stat {{ background: rgba(255,255,255,0.1); border-radius: 8px; padding: 8px 16px; }}
  .stat .val {{ font-size: 20px; font-weight: 700; color: #4fc3f7; }}
  .stat .label {{ font-size: 12px; opacity: 0.7; }}
  .section {{ padding: 16px 32px; }}
  .section h2 {{ font-size: 16px; color: #333; border-bottom: 2px solid #ddd; padding-bottom: 6px; }}
</style>
</head><body>
<div class="header">
  <h1>VoxHammer Voxel Coordinate Visualizer</h1>
  <div class="stats">
    <div class="stat"><div class="val">{len(data.get("src", []))}</div><div class="label">Source voxels</div></div>
    <div class="stat"><div class="val">{len(data.get("delete", []))}</div><div class="label">Delete voxels</div></div>
    <div class="stat"><div class="val">{fix_n}</div><div class="label">Preserved (fix)</div></div>
    <div class="stat"><div class="val">{bug_n}</div><div class="label">Preserved (bug)</div></div>
    <div class="stat"><div class="val" style="color:#ff5252">{falsely_deleted}</div><div class="label">Falsely deleted</div></div>
  </div>
</div>
<div class="section"><h2>Overview (4 panels)</h2>{overview_div}</div>
<div class="section"><h2>Fixed vs Bug Comparison</h2>{comparison_div}</div>
</body></html>"""


def print_stats(data):
    print("\n" + "=" * 50)
    print("Coord Stats")
    print("=" * 50)
    for key, label in [("src", "coords_src"), ("delete", "coords_delete"),
                       ("preserve_fix", "coords_preserve [fix]"),
                       ("preserve_bug", "coords_preserve [bug]")]:
        if key not in data:
            continue
        c = data[key]
        print(f"\n{label}: {len(c)} voxels")
        if len(c) > 0:
            for dim, name in enumerate(["X", "Y", "Z"]):
                vals = c[:, dim]
                print(f"  {name}: min={vals.min():2d}  max={vals.max():2d}  unique={len(np.unique(vals)):3d}")

    if "preserve_fix" in data and "preserve_bug" in data:
        fix_set = set(map(tuple, data["preserve_fix"].tolist()))
        bug_set = set(map(tuple, data["preserve_bug"].tolist()))
        falsely_deleted = fix_set - bug_set
        print(f"\n[Bug Analysis] Falsely deleted voxels: {len(falsely_deleted)}")
        print(f"  Fixed preserved: {len(fix_set)}, Bug preserved: {len(bug_set)}")


def serve(html_path, port):
    directory = os.path.dirname(os.path.abspath(html_path))
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=directory)
    with http.server.HTTPServer(("0.0.0.0", port), handler) as httpd:
        httpd.serve_forever()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug_dir", type=str, required=True,
                        help="Directory containing coords_*.npy")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Save directory (defaults to debug_dir)")
    parser.add_argument("--port", type=int, default=8765,
                        help="Web UI port (default: 8765)")
    args = parser.parse_args()

    save_dir = args.save_dir or args.debug_dir

    print(f"Loading coords: {args.debug_dir}")
    data = load_coords(args.debug_dir)
    if not data:
        print("No coord files found. Run first:")
        print("  VOXHAMMER_DEBUG_COORDS=1 python batch_step3_edit.py ...")
        return

    print_stats(data)

    html_path = os.path.join(save_dir, "index.html")
    print(f"\nGenerating web UI ...")
    html = build_index_html(data)
    with open(html_path, "w") as f:
        f.write(html)
    print(f"Saved: {html_path}")

    print(f"\n>>> Web UI: http://localhost:{args.port}/index.html")
    print(f">>> Press Ctrl+C to stop\n")
    try:
        serve(html_path, args.port)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
