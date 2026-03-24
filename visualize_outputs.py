"""
可视化 inference.py 各步骤的中间产物：
  - voxels.ply       (Step 2: 特征提取 - 体素化 mesh)
  - voxels_delete.ply (Step 3: Voxel Masking - 待删除区域)
  - features.npz     (Step 2: DINOv2 特征, PCA降至3D作为RGB)

输出保存至 <render_dir>/../vis/ (默认 outputs/vis/)
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from sklearn.decomposition import PCA


# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────

def read_ply_vertices(path: str) -> np.ndarray:
    """读取 PLY 文件顶点坐标，支持 ASCII 和 Binary，依赖 open3d。"""
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points)
    return pts.astype(np.float32)


def three_views(ax_list, pts, color, size=2, title=""):
    """在 3 个子图上分别绘制 XY / XZ / YZ 投影。"""
    labels = [("X", "Y"), ("X", "Z"), ("Y", "Z")]
    idx    = [(0, 1), (0, 2), (1, 2)]
    for ax, (xl, yl), (i, j) in zip(ax_list, labels, idx):
        ax.scatter(pts[:, i], pts[:, j], c=color, s=size, linewidths=0)
        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel(yl, fontsize=8)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
    ax_list[0].set_title(title, fontsize=9)


def scatter3d(ax, pts, color, size=2):
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
               c=color, s=size, linewidths=0, depthshade=True)
    ax.set_xlabel("X", fontsize=7)
    ax.set_ylabel("Y", fontsize=7)
    ax.set_zlabel("Z", fontsize=7)
    ax.tick_params(labelsize=5)


# ─────────────────────────────────────────────
# 1. 体素可视化
# ─────────────────────────────────────────────

def vis_voxels(voxels_path: str, delete_path: str, out_dir: str):
    pts_all    = read_ply_vertices(voxels_path)
    pts_delete = read_ply_vertices(delete_path)

    # 计算保留区域 (all - delete)，用最近邻近似去除
    # 这里直接用集合匹配（体素是离散的，精度足够）
    def pts_to_set(pts, scale=64):
        coords = np.round((pts + 0.5) * scale).astype(int)
        return set(map(tuple, coords))

    set_all    = pts_to_set(pts_all)
    set_delete = pts_to_set(pts_delete)
    set_keep   = set_all - set_delete

    def set_to_pts(s, scale=64):
        if not s:
            return np.zeros((0, 3), dtype=np.float32)
        arr = np.array(list(s), dtype=np.float32)
        return arr / scale - 0.5

    pts_keep   = set_to_pts(set_keep)
    pts_del    = set_to_pts(set_delete)

    # ── 图1: 3-view 投影 (保留=蓝, 删除=红) ──────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    fig.suptitle("Voxels Overview\n(Blue = keep, Red = delete region)", fontsize=11)

    if len(pts_keep) > 0:
        three_views(axes[0], pts_keep, color="royalblue",  size=3, title="Keep voxels")
    if len(pts_del) > 0:
        three_views(axes[1], pts_del,  color="tomato",     size=3, title="Delete voxels")

    plt.tight_layout()
    out_path = os.path.join(out_dir, "voxels_projections.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[vis] saved: {out_path}")

    # ── 图2: 3D 叠加图 ───────────────────────────────────────────
    fig = plt.figure(figsize=(10, 8))
    fig.suptitle("Voxels 3D (Blue=keep, Red=delete)", fontsize=11)
    ax = fig.add_subplot(111, projection="3d")
    if len(pts_keep) > 0:
        scatter3d(ax, pts_keep, color="royalblue", size=2)
    if len(pts_del) > 0:
        scatter3d(ax, pts_del,  color="tomato",    size=4)
    ax.set_title(f"total={len(pts_all)}  keep={len(pts_keep)}  delete={len(pts_del)}", fontsize=9)
    out_path = os.path.join(out_dir, "voxels_3d.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[vis] saved: {out_path}")

    # ── 图3: 删除区域在体素网格中的位置（切片热图）──────────────
    # 统计每个 Z 层有多少 delete 体素
    if len(pts_del) > 0:
        coords_del = np.round((pts_del + 0.5) * 64).astype(int)
        z_counts = np.bincount(coords_del[:, 2], minlength=64)
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.bar(range(64), z_counts, color="tomato", width=1)
        ax.set_xlabel("Z slice (voxel index)")
        ax.set_ylabel("# delete voxels")
        ax.set_title("Delete region distribution along Z axis")
        out_path = os.path.join(out_dir, "voxels_delete_z_dist.png")
        fig.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"[vis] saved: {out_path}")


# ─────────────────────────────────────────────
# 2. Features 可视化
# ─────────────────────────────────────────────

def vis_features(features_path: str, out_dir: str):
    data = np.load(features_path)
    indices     = data["indices"].astype(np.float32)   # (N, 3) uint8 → grid coords
    patchtokens = data["patchtokens"].astype(np.float32)  # (N, 1024)

    N = len(indices)
    print(f"[vis] features: {N} voxels, dim={patchtokens.shape[1]}")

    # 体素坐标映射回 [-0.5, 0.5]
    pts = (indices + 0.5) / 64 - 0.5   # (N, 3)

    # ── PCA 降维到 3 维，映射为 RGB ───────────────────────────────
    print("[vis] running PCA on features ...")
    pca = PCA(n_components=3, random_state=0)
    feat_3d = pca.fit_transform(patchtokens)            # (N, 3)
    explained = pca.explained_variance_ratio_

    # 归一化到 [0, 1]
    def normalize_01(x):
        mn, mx = x.min(0), x.max(0)
        return (x - mn) / (mx - mn + 1e-8)

    rgb = normalize_01(feat_3d)   # (N, 3)

    # ── 图1: 3-view 投影，按 PCA-RGB 着色 ────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle(
        f"DINOv2 Features — PCA→RGB  ({N} voxels)\n"
        f"explained variance: PC1={explained[0]:.1%}  PC2={explained[1]:.1%}  PC3={explained[2]:.1%}",
        fontsize=10
    )
    labels = [("X", "Y"), ("X", "Z"), ("Y", "Z")]
    idx    = [(0, 1), (0, 2), (1, 2)]
    view_titles = ["Top (XY)", "Front (XZ)", "Side (YZ)"]
    for ax, (xl, yl), (i, j), vt in zip(axes, labels, idx, view_titles):
        ax.scatter(pts[:, i], pts[:, j], c=rgb, s=2, linewidths=0)
        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel(yl, fontsize=8)
        ax.set_aspect("equal")
        ax.set_title(vt, fontsize=9)
        ax.tick_params(labelsize=6)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "features_pca_projections.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[vis] saved: {out_path}")

    # ── 图2: 3D 散点，按 PCA-RGB 着色 ────────────────────────────
    fig = plt.figure(figsize=(9, 8))
    fig.suptitle("DINOv2 Features 3D (PCA→RGB color)", fontsize=11)
    ax = fig.add_subplot(111, projection="3d")
    scatter3d(ax, pts, color=rgb, size=3)
    out_path = os.path.join(out_dir, "features_pca_3d.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[vis] saved: {out_path}")

    # ── 图3: 特征模长热图（3-view）────────────────────────────────
    norms = np.linalg.norm(patchtokens, axis=1)   # (N,)
    norm_color = plt.cm.plasma(normalize_01(norms.reshape(-1, 1)).ravel())[:, :3]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Feature L2 Norm (plasma colormap)", fontsize=10)
    for ax, (xl, yl), (i, j), vt in zip(axes, labels, idx, view_titles):
        sc = ax.scatter(pts[:, i], pts[:, j], c=norms, cmap="plasma", s=2, linewidths=0)
        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel(yl, fontsize=8)
        ax.set_aspect("equal")
        ax.set_title(vt, fontsize=9)
        ax.tick_params(labelsize=6)
    plt.colorbar(sc, ax=axes[-1], label="L2 norm", shrink=0.8)
    plt.tight_layout()
    out_path = os.path.join(out_dir, "features_norm_projections.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[vis] saved: {out_path}")

    # ── 图4: 各 PC 分量的直方图 ───────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    fig.suptitle("PCA Component Distributions", fontsize=10)
    colors = ["#e74c3c", "#2ecc71", "#3498db"]
    for k, (ax, c) in enumerate(zip(axes, colors)):
        ax.hist(feat_3d[:, k], bins=80, color=c, alpha=0.8, edgecolor="none")
        ax.set_title(f"PC{k+1}  (var={explained[k]:.1%})", fontsize=9)
        ax.set_xlabel("value", fontsize=8)
        ax.tick_params(labelsize=6)
    plt.tight_layout()
    out_path = os.path.join(out_dir, "features_pca_hist.png")
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[vis] saved: {out_path}")


# ─────────────────────────────────────────────
# 3. 渲染图 Overview
# ─────────────────────────────────────────────

def vis_renders(render_dir: str, out_dir: str, n_show: int = 16):
    import glob
    imgs = sorted(glob.glob(os.path.join(render_dir, "*.png")))
    if not imgs:
        return
    imgs = imgs[:n_show]
    cols = 8
    rows = (len(imgs) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for ax, img_path in zip(axes, imgs):
        img = plt.imread(img_path)
        ax.imshow(img)
        ax.set_title(os.path.basename(img_path), fontsize=5)
    fig.suptitle(f"Multi-view renders (first {len(imgs)} / {len(sorted(glob.glob(os.path.join(render_dir, '*.png'))))})  ← Step 1 output", fontsize=10)
    plt.tight_layout()
    out_path = os.path.join(out_dir, "renders_overview.png")
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[vis] saved: {out_path}")


# ─────────────────────────────────────────────
# 4. Summary card
# ─────────────────────────────────────────────

def vis_summary(render_dir: str, out_dir: str):
    import glob

    voxels_path  = os.path.join(render_dir, "voxels.ply")
    delete_path  = os.path.join(render_dir, "voxels_delete.ply")
    features_path = os.path.join(render_dir, "features.npz")
    renders = sorted(glob.glob(os.path.join(render_dir, "*.png")))

    import open3d as o3d
    pts_all    = np.asarray(o3d.io.read_point_cloud(voxels_path).points)
    pts_delete = np.asarray(o3d.io.read_point_cloud(delete_path).points)

    data = np.load(features_path)
    patchtokens = data["patchtokens"].astype(np.float32)
    feat_dim = patchtokens.shape[1]
    norms = np.linalg.norm(patchtokens, axis=1)

    fig = plt.figure(figsize=(14, 6))
    fig.suptitle("VoxHammer Inference — Output Summary", fontsize=13, fontweight="bold")
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.35)

    # 示例渲染图
    if renders:
        ax_r = fig.add_subplot(gs[0, 0])
        ax_r.imshow(plt.imread(renders[0]))
        ax_r.set_title("Step 1: render sample\n(000.png)", fontsize=8)
        ax_r.axis("off")

    # 体素 XY
    ax_v = fig.add_subplot(gs[0, 1])
    ax_v.scatter(pts_all[:, 0], pts_all[:, 1], c="royalblue", s=1, label=f"all ({len(pts_all)})")
    ax_v.scatter(pts_delete[:, 0], pts_delete[:, 1], c="tomato", s=2, label=f"delete ({len(pts_delete)})")
    ax_v.set_aspect("equal")
    ax_v.set_title("Step 2/3: voxels (XY)\nblue=all  red=delete", fontsize=8)
    ax_v.legend(fontsize=6, markerscale=3)

    # 特征模长直方图
    ax_n = fig.add_subplot(gs[0, 2])
    ax_n.hist(norms, bins=60, color="#9b59b6", edgecolor="none")
    ax_n.set_title(f"Step 2: feature norms\ndim={feat_dim}  N={len(norms)}", fontsize=8)
    ax_n.set_xlabel("L2 norm", fontsize=7)
    ax_n.tick_params(labelsize=6)

    # PCA 特征 XY
    pca = PCA(n_components=3, random_state=0)
    feat_3d = pca.fit_transform(patchtokens)
    def norm01(x): return (x - x.min(0)) / (x.max(0) - x.min(0) + 1e-8)
    rgb = norm01(feat_3d)
    pts_f = (data["indices"].astype(np.float32) + 0.5) / 64 - 0.5
    ax_f = fig.add_subplot(gs[0, 3])
    ax_f.scatter(pts_f[:, 0], pts_f[:, 1], c=rgb, s=1)
    ax_f.set_aspect("equal")
    ax_f.set_title("Step 2: features PCA→RGB\n(top view XY)", fontsize=8)

    # 体素 XZ
    ax_v2 = fig.add_subplot(gs[1, 1])
    ax_v2.scatter(pts_all[:, 0], pts_all[:, 2], c="royalblue", s=1)
    ax_v2.scatter(pts_delete[:, 0], pts_delete[:, 2], c="tomato", s=2)
    ax_v2.set_aspect("equal")
    ax_v2.set_title("Voxels (XZ, front view)", fontsize=8)

    # 特征 PCA XZ
    ax_f2 = fig.add_subplot(gs[1, 3])
    ax_f2.scatter(pts_f[:, 0], pts_f[:, 2], c=rgb, s=1)
    ax_f2.set_aspect("equal")
    ax_f2.set_title("Features PCA→RGB\n(front view XZ)", fontsize=8)

    # 文字说明
    ax_txt = fig.add_subplot(gs[1, 0])
    ax_txt.axis("off")
    info = (
        f"render_dir: {os.path.basename(render_dir)}\n\n"
        f"Step 1 → {len(renders)} PNGs + transforms.json + mesh.ply\n"
        f"Step 2 → voxels.ply ({len(pts_all)} pts)\n"
        f"         features.npz ({len(norms)}×{feat_dim}, fp16)\n"
        f"Step 3 → voxels_delete.ply ({len(pts_delete)} pts)\n"
        f"         (edit region: {len(pts_delete)/len(pts_all)*100:.1f}% of all voxels)\n"
        f"Step 4 → output.glb"
    )
    ax_txt.text(0.05, 0.95, info, transform=ax_txt.transAxes,
                fontsize=7.5, verticalalignment="top", fontfamily="monospace",
                bbox=dict(boxstyle="round", facecolor="#f0f0f0", alpha=0.8))

    # PCA 方差说明
    ax_pca = fig.add_subplot(gs[1, 2])
    ev = pca.explained_variance_ratio_
    ax_pca.bar(["PC1", "PC2", "PC3"], ev * 100, color=["#e74c3c", "#2ecc71", "#3498db"])
    ax_pca.set_ylabel("Explained variance (%)", fontsize=7)
    ax_pca.set_title("Feature PCA variance", fontsize=8)
    ax_pca.tick_params(labelsize=7)

    out_path = os.path.join(out_dir, "summary.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[vis] saved: {out_path}")


# ─────────────────────────────────────────────
# main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Visualize VoxHammer inference outputs")
    parser.add_argument("--render_dir", type=str, default="outputs/render",
                        help="Directory containing render outputs (voxels.ply, features.npz, ...)")
    parser.add_argument("--vis_dir", type=str, default=None,
                        help="Output directory for visualizations (default: outputs/vis/)")
    parser.add_argument("--n_render", type=int, default=16,
                        help="Number of render images to show in overview")
    args = parser.parse_args()

    if args.vis_dir is None:
        parent = os.path.dirname(os.path.abspath(args.render_dir))
        args.vis_dir = os.path.join(parent, "vis")
    os.makedirs(args.vis_dir, exist_ok=True)
    print(f"[vis] output dir: {args.vis_dir}")

    render_dir    = args.render_dir
    voxels_path   = os.path.join(render_dir, "voxels.ply")
    delete_path   = os.path.join(render_dir, "voxels_delete.ply")
    features_path = os.path.join(render_dir, "features.npz")

    for p in [voxels_path, delete_path, features_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required file not found: {p}")

    print("\n[1/4] Visualizing renders overview ...")
    vis_renders(render_dir, args.vis_dir, n_show=args.n_render)

    print("\n[2/4] Visualizing voxels ...")
    vis_voxels(voxels_path, delete_path, args.vis_dir)

    print("\n[3/4] Visualizing features ...")
    vis_features(features_path, args.vis_dir)

    print("\n[4/4] Generating summary card ...")
    vis_summary(render_dir, args.vis_dir)

    print(f"\nDone! All visualizations saved to: {args.vis_dir}")
    print("Files:")
    for f in sorted(os.listdir(args.vis_dir)):
        size = os.path.getsize(os.path.join(args.vis_dir, f))
        print(f"  {f}  ({size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
