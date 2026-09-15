import argparse
import json
import os
import shutil
from glob import glob
from pathlib import Path

import cv2
import numpy as np

from bpyrenderer import SceneManager
from bpyrenderer.camera import add_camera
from bpyrenderer.camera.layout import get_camera_positions_on_sphere
from bpyrenderer.engine import init_render_engine
from bpyrenderer.environment import set_env_map
from bpyrenderer.importer import load_file
from bpyrenderer.render_output import enable_color_output, enable_depth_output

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

VIEW_SPECS = [
    ("front", 0.0),
    ("left", 90.0),
    ("back", 180.0),
    ("right", 270.0),
]
DEFAULT_ENV_MAP = "assets/preset/brown_photostudio_02_1k.exr"


def _ensure_clean_dir(path: str) -> None:
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)


def _resolve_env_map(env_map: str) -> str:
    env_map_path = Path(env_map)
    if env_map_path.exists():
        return str(env_map_path)

    repo_root = Path(__file__).resolve().parents[1]
    candidate = repo_root / env_map
    if candidate.exists():
        return str(candidate)

    raise FileNotFoundError(
        f"Environment map not found: {env_map}. "
        "Pass --env_map explicitly or run from the VoxHammer repo."
    )


def _write_meta(
    output_path: str,
    width: int,
    height: int,
    cameras,
    cam_mats,
    elevations,
    azimuths,
) -> None:
    meta_info = {"width": width, "height": height, "views": []}
    for i, (view_name, _) in enumerate(VIEW_SPECS):
        meta_info["views"].append(
            {
                "index": f"{i:04d}",
                "view_name": view_name,
                "projection_type": cameras[i].data.type,
                "ortho_scale": cameras[i].data.ortho_scale,
                "camera_angle_x": cameras[i].data.angle_x,
                "elevation_deg": float(elevations[i]),
                "azimuth_deg": float(azimuths[i]),
                "transform_matrix": cam_mats[i].tolist(),
                "render_rgba": f"render_{view_name}.png",
                "render_rgb": f"rgb_{view_name}.png",
                "mask": f"mask_{view_name}.png",
                "overlay": f"overlay_{view_name}.png",
                "visual": f"visual_{view_name}.png",
            }
        )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(meta_info, f, indent=2)


def render_model(
    input_model: str,
    output_dir: str,
    elevation: float,
    front_azimuth: float,
    radius: float,
    width: int,
    height: int,
    engine: str,
    samples: int,
    env_map: str,
) -> None:
    _ensure_clean_dir(output_dir)

    init_render_engine(engine, render_samples=samples)
    scene_manager = SceneManager()
    scene_manager.clear(reset_keyframes=True)

    load_file(input_model)
    scene_manager.smooth()
    scene_manager.clear_normal_map()
    scene_manager.set_material_transparency(False)
    scene_manager.set_materials_opaque()
    set_env_map(env_map)

    azimuths = [float((front_azimuth + offset) % 360.0) for _, offset in VIEW_SPECS]
    _, cam_mats, elevations, azimuth_values = get_camera_positions_on_sphere(
        center=(0, 0, 0),
        radius=radius,
        elevations=[elevation],
        azimuths=azimuths,
    )

    cameras = []
    for i, camera_mat in enumerate(cam_mats):
        camera = add_camera(camera_mat, "PERSP", add_frame=i < len(cam_mats) - 1)
        cameras.append(camera)

    enable_color_output(
        width,
        height,
        output_dir,
        file_format="PNG",
        mode="IMAGE",
        film_transparent=True,
    )
    enable_depth_output(output_dir)
    scene_manager.render()

    _write_meta(
        os.path.join(output_dir, "meta.json"),
        width,
        height,
        cameras,
        cam_mats,
        elevations=[np.rad2deg(v) for v in elevations],
        azimuths=[np.rad2deg(v) for v in azimuth_values],
    )


def load_depth(depth_path: str) -> tuple[np.ndarray, np.ndarray]:
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)[..., 0]
    mask = ~(depth > 1000.0)
    depth[mask < 0.5] = 10000.0
    return depth, mask


def rgba_to_white_bgr(rgba_img: np.ndarray) -> np.ndarray:
    bgr = rgba_img[..., :3].astype(np.float32)
    alpha = (rgba_img[..., 3].astype(np.float32) / 255.0)[..., np.newaxis]
    white_bg = np.full_like(bgr, 255.0)
    return bgr * alpha + white_bg * (1.0 - alpha)


def build_overlay_image(bgr_img: np.ndarray, mask_img: np.ndarray) -> np.ndarray:
    overlay = bgr_img.copy()
    active = mask_img > 0
    overlay_color = np.array([0.0, 0.0, 255.0], dtype=np.float32)
    overlay[active] = 0.65 * overlay[active] + 0.35 * overlay_color
    return overlay


def build_masked_visual(bgr_img: np.ndarray, mask_img: np.ndarray) -> np.ndarray:
    visual = bgr_img.copy()
    visual[mask_img > 0] = 0.0
    return visual


def process(
    source_model: str,
    mask_model: str,
    output_dir: str,
    elevation: float,
    front_azimuth: float,
    radius: float,
    width: int,
    height: int,
    engine: str,
    samples: int,
    env_map: str,
    keep_intermediate: bool,
) -> None:
    tmp_root = os.path.join(output_dir, "_tmp")
    model_dir = os.path.join(tmp_root, "model")
    mask_dir = os.path.join(tmp_root, "mask")
    final_dir = os.path.join(output_dir, "canonical_views")

    _ensure_clean_dir(final_dir)
    _ensure_clean_dir(tmp_root)

    render_model(
        source_model,
        model_dir,
        elevation=elevation,
        front_azimuth=front_azimuth,
        radius=radius,
        width=width,
        height=height,
        engine=engine,
        samples=samples,
        env_map=env_map,
    )
    render_model(
        mask_model,
        mask_dir,
        elevation=elevation,
        front_azimuth=front_azimuth,
        radius=radius,
        width=width,
        height=height,
        engine=engine,
        samples=samples,
        env_map=env_map,
    )

    model_depths = sorted(glob(os.path.join(model_dir, "*.exr")))
    mask_depths = sorted(glob(os.path.join(mask_dir, "*.exr")))
    model_rgba_paths = sorted(glob(os.path.join(model_dir, "render_*.png")))

    if not (len(model_depths) == len(mask_depths) == len(model_rgba_paths) == len(VIEW_SPECS)):
        raise ValueError(
            "Expected exactly four rendered views for model, mask, and depth outputs. "
            f"Got model_depths={len(model_depths)}, mask_depths={len(mask_depths)}, "
            f"model_rgba_paths={len(model_rgba_paths)}."
        )

    with open(os.path.join(model_dir, "meta.json"), "r", encoding="utf-8") as f:
        model_meta = json.load(f)

    for i, (view_name, _) in enumerate(VIEW_SPECS):
        model_depth, _ = load_depth(model_depths[i])
        mask_depth, mask_visible = load_depth(mask_depths[i])

        diff_mask = (model_depth - mask_depth > 1e-4).astype(np.uint8)
        diff_mask[mask_visible <= 0.5] = 0

        rgba_img = cv2.imread(model_rgba_paths[i], cv2.IMREAD_UNCHANGED)
        if rgba_img is None or rgba_img.shape[-1] != 4:
            raise ValueError(f"Unexpected render format: {model_rgba_paths[i]}")

        white_bgr = rgba_to_white_bgr(rgba_img)
        overlay = build_overlay_image(white_bgr, diff_mask)
        visual = build_masked_visual(white_bgr, diff_mask)

        shutil.copy(model_rgba_paths[i], os.path.join(final_dir, f"render_{view_name}.png"))
        cv2.imwrite(os.path.join(final_dir, f"rgb_{view_name}.png"), white_bgr.astype(np.uint8))
        cv2.imwrite(os.path.join(final_dir, f"mask_{view_name}.png"), diff_mask * 255)
        cv2.imwrite(os.path.join(final_dir, f"overlay_{view_name}.png"), overlay.astype(np.uint8))
        cv2.imwrite(os.path.join(final_dir, f"visual_{view_name}.png"), visual.astype(np.uint8))

    with open(os.path.join(final_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "width": width,
                "height": height,
                "elevation_deg": elevation,
                "front_azimuth_deg": front_azimuth,
                "views": model_meta["views"],
            },
            f,
            indent=2,
        )

    shutil.copy(source_model, os.path.join(output_dir, "model.glb"))
    shutil.copy(mask_model, os.path.join(output_dir, "mask.glb"))

    if not keep_intermediate:
        shutil.rmtree(tmp_root)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render canonical front/left/back/right views and 3D edit masks."
    )
    parser.add_argument("--source_model", type=str, required=True)
    parser.add_argument("--mask_model", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--elevation", type=float, default=0.0)
    parser.add_argument("--front_azimuth", type=float, default=0.0)
    parser.add_argument("--radius", type=float, default=1.8)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument(
        "--engine",
        type=str,
        default="CYCLES",
        choices=["CYCLES", "BLENDER_EEVEE"],
    )
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--env_map", type=str, default=DEFAULT_ENV_MAP)
    parser.add_argument("--keep_intermediate", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    process(
        source_model=args.source_model,
        mask_model=args.mask_model,
        output_dir=args.output_dir,
        elevation=args.elevation,
        front_azimuth=args.front_azimuth,
        radius=args.radius,
        width=args.width,
        height=args.height,
        engine=args.engine,
        samples=args.samples,
        env_map=_resolve_env_map(args.env_map),
        keep_intermediate=args.keep_intermediate,
    )

    print(
        "Rendering completed. Outputs are in "
        f"{os.path.join(args.output_dir, 'canonical_views')}"
    )
    print(
        "Generated files per view: render_*.png, rgb_*.png, mask_*.png, "
        "overlay_*.png, visual_*.png, meta.json"
    )


if __name__ == "__main__":
    main()
