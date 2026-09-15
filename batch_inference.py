"""
Batch inference script for Edit3D-Bench dataset.

Usage:
    python batch_inference.py \
        --gt_root /cache/wangxinxing/huggingface/hub/datasets--huanngzh--Edit3D-Bench/snapshots/7ad25a53dd19e6273e9e204862fed64cb11bba33/data \
        --output_dir exp_comparison/VoxHammer \
        --render_cache temp/renders \
        [--dataset GSO]            # optional: only run GSO or PartObjaverse-Tiny
        [--skip_existing]          # skip if edit.glb already exists

    python batch_inference.py \
    --gt_root /cache/wangxinxing/huggingface/hub/datasets--huanngzh--Edit3D-Bench/snapshots/7ad25a53dd19e6273e9e204862fed64cb11bba33/data \
    --output_dir /cache/wangxinxing/data/temp/vox_hammer_predictions \
    --render_cache /cache/wangxinxing/data/temp/renders
"""

import os
import json
import random
import argparse
import traceback
from pathlib import Path

import numpy as np
import torch

from inference import run_3d_rendering, run_feature_extraction, run_voxel_masking, run_3d_editing
from trellis.pipelines import TrellisImageTo3DPipeline


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


SHARED_FILES = ["transforms.json", "mesh.ply", "voxels.ply"]


def setup_prompt_render_dir(shared_render_dir: str, prompt_render_dir: str):
    """
    Create a per-prompt render dir that symlinks shared files from the object-level render dir.
    Only transforms.json, mesh.ply, voxels.ply are shared; features.npz may also be reused.
    """
    os.makedirs(prompt_render_dir, exist_ok=True)
    for fname in SHARED_FILES + ["features.npz"]:
        src = os.path.join(shared_render_dir, fname)
        dst = os.path.join(prompt_render_dir, fname)
        if os.path.exists(src) and not os.path.exists(dst):
            os.symlink(os.path.abspath(src), dst)


def run_batch(
    gt_root: str,
    output_dir: str,
    render_cache: str,
    dataset_filter: str | None,
    skip_existing: bool,
    pipeline,
    seed: int = 42,
    soft_mask: bool = False,
    soft_mask_dilation: int = 2,
    soft_mask_sigma: float = 1.0,
    slat_soft_mask: bool = False,
    slat_soft_mask_dilation: int = 2,
    slat_soft_mask_sigma: float = 1.0,
):
    metadata_path = os.path.join(gt_root, "metadata.json")
    with open(metadata_path) as f:
        metadata = json.load(f)

    if dataset_filter:
        metadata = [m for m in metadata if m["dataset"] == dataset_filter]

    args_seed = seed

    total = len(metadata) * 3
    done = 0
    failed = []

    print(f"Total tasks: {total} ({len(metadata)} objects × 3 prompts)")

    for entry in metadata:
        dataset = entry["dataset"]
        object_name = entry["source_model"]
        source_prompt = entry.get("source_prompt", "")

        input_model = os.path.join(gt_root, dataset, object_name, "source_model", "model.glb")
        if not os.path.exists(input_model):
            print(f"[SKIP] source model not found: {input_model}")
            continue

        # Shared render dir per object (rendering + feature extraction reused across prompts)
        shared_render_dir = os.path.join(render_cache, dataset, object_name)
        os.makedirs(shared_render_dir, exist_ok=True)

        # Step 1 & 2 done once per object
        try:
            run_3d_rendering(input_model, shared_render_dir)
            run_feature_extraction(shared_render_dir)
        except Exception as e:
            print(f"[ERROR] Render/Feature failed for {dataset}/{object_name}: {e}")
            traceback.print_exc()
            # mark all 3 prompts as failed
            for i in range(1, 4):
                failed.append(f"{dataset}/{object_name}/prompt_{i}")
            continue

        for prompt_idx in range(1, 4):
            prompt_key = f"prompt_{prompt_idx}"
            target_prompt = entry.get(prompt_key, "")

            prompt_dir_gt = os.path.join(gt_root, dataset, object_name, prompt_key)
            mask_glb = os.path.join(prompt_dir_gt, "3d_edit_region.glb")
            image_dir = prompt_dir_gt  # contains 2d_render.png, 2d_edit.png, 2d_mask.png

            output_glb = os.path.join(output_dir, dataset, object_name, prompt_key, "edit.glb")

            if skip_existing and os.path.exists(output_glb):
                print(f"[SKIP] already exists: {output_glb}")
                done += 1
                continue

            if not os.path.exists(mask_glb):
                print(f"[SKIP] mask not found: {mask_glb}")
                continue

            os.makedirs(os.path.dirname(output_glb), exist_ok=True)

            # Per-prompt render dir (symlinks to shared, adds its own voxels_delete.ply)
            prompt_render_dir = os.path.join(render_cache, dataset, object_name, prompt_key)
            setup_prompt_render_dir(shared_render_dir, prompt_render_dir)

            print(f"\n[{done+1}/{total}] {dataset}/{object_name}/{prompt_key}")
            print(f"  target_prompt: {target_prompt}")

            try:
                run_voxel_masking(mask_glb, prompt_render_dir)
                # 所有样本统一使用显式传入的 base seed。
                # 例如传 --seed 42，则每个样本都使用 42。
                set_seed(args_seed)
                run_3d_editing(
                    pipeline=pipeline,
                    render_dir=prompt_render_dir,
                    output_path=output_glb,
                    image_dir=image_dir,
                    is_text=False,
                    source_prompt=source_prompt,
                    target_prompt=target_prompt,
                    soft_mask=soft_mask,
                    soft_mask_dilation=soft_mask_dilation,
                    soft_mask_sigma=soft_mask_sigma,
                    slat_soft_mask=slat_soft_mask,
                    slat_soft_mask_dilation=slat_soft_mask_dilation,
                    slat_soft_mask_sigma=slat_soft_mask_sigma,
                )
                done += 1
                print(f"  -> saved: {output_glb}")
            except Exception as e:
                print(f"[ERROR] {dataset}/{object_name}/{prompt_key}: {e}")
                traceback.print_exc()
                failed.append(f"{dataset}/{object_name}/{prompt_key}")

    print(f"\n{'='*60}")
    print(f"Batch done. Success: {done}/{total}, Failed: {len(failed)}")
    if failed:
        print("Failed tasks:")
        for f in failed:
            print(f"  {f}")

    # Save failed list
    if failed:
        failed_log = os.path.join(output_dir, "failed.txt")
        with open(failed_log, "w") as fp:
            fp.write("\n".join(failed))
        print(f"Failed list saved to: {failed_log}")


def main():
    parser = argparse.ArgumentParser(description="Batch inference for Edit3D-Bench")
    parser.add_argument(
        "--gt_root",
        type=str,
        default="/cache/wangxinxing/huggingface/hub/datasets--huanngzh--Edit3D-Bench/snapshots/7ad25a53dd19e6273e9e204862fed64cb11bba33/data",
        help="Path to Edit3D-Bench data root",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/cache/wangxinxing/data/temp/vox_hammer_predictions",
        help="Output directory for edit.glb results",
    )
    parser.add_argument(
        "--render_cache",
        type=str,
        default="/cache/wangxinxing/data/temp/renders",
        help="Cache directory for intermediate render files",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=["GSO", "PartObjaverse-Tiny"],
        help="Only process one dataset subset (default: both)",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        default=True,
        help="Skip if edit.glb already exists (default: True)",
    )
    parser.add_argument(
        "--no_skip_existing",
        dest="skip_existing",
        action="store_false",
        help="Re-run even if edit.glb already exists",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for reproducibility (each sample gets a deterministic per-sample seed derived from this)",
    )
    parser.add_argument(
        "--soft_mask",
        action="store_true",
        help="Use dilation + Gaussian falloff soft mask for ST latent replacement",
    )
    parser.add_argument(
        "--soft_mask_dilation",
        type=int,
        default=2,
        help="3D dilation radius (in voxels) for soft mask",
    )
    parser.add_argument(
        "--soft_mask_sigma",
        type=float,
        default=1.0,
        help="3D Gaussian sigma (in voxels) for soft mask",
    )
    parser.add_argument(
        "--slat_soft_mask",
        action="store_true",
        help="Use dilation + Gaussian falloff soft mask for SLAT latent/source feature blending",
    )
    parser.add_argument(
        "--slat_soft_mask_dilation",
        type=int,
        default=2,
        help="3D dilation radius (in voxels) for SLAT soft mask",
    )
    parser.add_argument(
        "--slat_soft_mask_sigma",
        type=float,
        default=1.0,
        help="3D Gaussian sigma (in voxels) for SLAT soft mask",
    )
    args = parser.parse_args()

    set_seed(args.seed)

    print("Loading pipeline...")
    pipeline = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
    pipeline.cuda()
    print("Pipeline loaded.")

    run_batch(
        gt_root=args.gt_root,
        output_dir=args.output_dir,
        render_cache=args.render_cache,
        dataset_filter=args.dataset,
        skip_existing=args.skip_existing,
        pipeline=pipeline,
        seed=args.seed,
        soft_mask=args.soft_mask,
        soft_mask_dilation=args.soft_mask_dilation,
        soft_mask_sigma=args.soft_mask_sigma,
        slat_soft_mask=args.slat_soft_mask,
        slat_soft_mask_dilation=args.slat_soft_mask_dilation,
        slat_soft_mask_sigma=args.slat_soft_mask_sigma,
    )


if __name__ == "__main__":
    main()
