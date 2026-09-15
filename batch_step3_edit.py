"""
Step 3: Batch 3D editing for all models in Edit3D-Bench.

Usage:
    python batch_step3_edit.py \
        --gt_root /cache/wangxinxing/huggingface/hub/datasets--huanngzh--Edit3D-Bench/snapshots/7ad25a53dd19e6273e9e204862fed64cb11bba33/data \
        --output_dir /cache/wangxinxing/data/temp/vox_hammer_predictions \
        --render_cache /cache/wangxinxing/data/temp/renders \
        [--dataset GSO]
        [--skip_existing]
"""

import os
import json
import time
import random
import argparse
import traceback
import gc

import numpy as np
import torch

from inference import run_voxel_masking, run_3d_editing
from trellis.pipelines import TrellisImageTo3DPipeline


SHARED_FILES = ["transforms.json", "mesh.ply", "voxels.ply"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cleanup_after_task():
    """Best-effort cleanup between prompts to reduce long-running memory growth."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass


def format_cuda_memory() -> str | None:
    if not torch.cuda.is_available():
        return None
    try:
        device = torch.cuda.current_device()
        allocated = torch.cuda.memory_allocated(device) / 1024**3
        reserved = torch.cuda.memory_reserved(device) / 1024**3
        peak_allocated = torch.cuda.max_memory_allocated(device) / 1024**3
        peak_reserved = torch.cuda.max_memory_reserved(device) / 1024**3
        return (
            f"cuda_mem alloc={allocated:.2f}GiB reserved={reserved:.2f}GiB "
            f"peak_alloc={peak_allocated:.2f}GiB peak_reserved={peak_reserved:.2f}GiB"
        )
    except Exception:
        return None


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


def run_batch_edit(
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

    prompt_tasks = []
    for entry in metadata:
        dataset = entry["dataset"]
        object_name = entry["source_model"]
        for prompt_idx in range(1, 4):
            prompt_key = f"prompt_{prompt_idx}"
            prompt_dir_gt = os.path.join(gt_root, dataset, object_name, prompt_key)
            mask_glb = os.path.join(prompt_dir_gt, "3d_edit_region.glb")
            if not entry.get(prompt_key) or not os.path.exists(mask_glb):
                continue
            prompt_tasks.append((entry, prompt_idx))

    total = len(prompt_tasks)
    done = 0
    skipped = 0
    failed = []
    infer_times: list[float] = []
    batch_start = time.time()

    print(f"Total editing tasks: {total} selected prompt(s)")

    for entry, prompt_idx in prompt_tasks:
        dataset = entry["dataset"]
        object_name = entry["source_model"]
        source_prompt = entry.get("source_prompt", "")

        shared_render_dir = os.path.join(render_cache, dataset, object_name)
        features_path = os.path.join(shared_render_dir, "features.npz")
        if not os.path.exists(features_path):
            print(f"[SKIP] features not found (run step1+step2 first): {shared_render_dir}")
            failed.append(f"{dataset}/{object_name}/prompt_{prompt_idx}")
            continue

        prompt_key = f"prompt_{prompt_idx}"
        target_prompt = entry.get(prompt_key, "")

        prompt_dir_gt = os.path.join(gt_root, dataset, object_name, prompt_key)
        mask_glb = os.path.join(prompt_dir_gt, "3d_edit_region.glb")
        image_dir = prompt_dir_gt

        output_glb = os.path.join(output_dir, dataset, object_name, prompt_key, "edit.glb")

        if skip_existing and os.path.exists(output_glb):
            print(f"[SKIP] already exists: {output_glb}")
            done += 1
            skipped += 1
            continue

        if not os.path.exists(mask_glb):
            print(f"[SKIP] mask not found: {mask_glb}")
            continue

        os.makedirs(os.path.dirname(output_glb), exist_ok=True)

        prompt_render_dir = os.path.join(render_cache, dataset, object_name, prompt_key)
        setup_prompt_render_dir(shared_render_dir, prompt_render_dir)

        print(f"\n[{done+1}/{total}] {dataset}/{object_name}/{prompt_key}")
        print(f"  target_prompt: {target_prompt}")

        try:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            run_voxel_masking(mask_glb, prompt_render_dir)
            # Keep every prompt on the same explicit seed instead of deriving
            # a per-sample offset. When --seed 42 is passed, each sample uses 42.
            set_seed(seed)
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
            elapsed = time.time() - t0
            infer_times.append(elapsed)
            done += 1
            print(f"  -> saved: {output_glb}  ({elapsed:.1f}s)")

            remaining = total - done - len(failed)
            if remaining > 0 and infer_times:
                avg = sum(infer_times) / len(infer_times)
                eta_sec = avg * remaining
                h, m, s = int(eta_sec // 3600), int(eta_sec % 3600 // 60), int(eta_sec % 60)
                wall = time.time() - batch_start
                wall_h, wall_m, wall_s = int(wall // 3600), int(wall % 3600 // 60), int(wall % 60)
                print(f"  [进度] 完成 {done}/{total} (跳过 {skipped})  "
                      f"平均 {avg:.1f}s/个  "
                      f"已用 {wall_h:02d}:{wall_m:02d}:{wall_s:02d}  "
                      f"预计剩余 {h:02d}:{m:02d}:{s:02d}")
        except Exception as e:
            print(f"[ERROR] {dataset}/ {object_name}/ {prompt_key}: {e}")
            traceback.print_exc()
            failed.append(f"{dataset}/{object_name}/{prompt_key}")
        finally:
            mem_stats_before = format_cuda_memory()
            cleanup_after_task()
            if mem_stats_before:
                print(f"  [清理前] {mem_stats_before}")
                mem_stats_after = format_cuda_memory()
                if mem_stats_after:
                    print(f"  [清理后] {mem_stats_after}")

    total_wall = time.time() - batch_start
    tw_h, tw_m, tw_s = int(total_wall // 3600), int(total_wall % 3600 // 60), int(total_wall % 60)
    print(f"\n{'='*60}")
    print(f"Step 3 done. Success: {done}/{total}, Failed: {len(failed)}, "
          f"Total time: {tw_h:02d}:{tw_m:02d}:{tw_s:02d}")
    if infer_times:
        print(f"  Inference avg: {sum(infer_times)/len(infer_times):.1f}s, "
              f"min: {min(infer_times):.1f}s, max: {max(infer_times):.1f}s")
    if failed:
        print("Failed tasks:")
        for f in failed:
            print(f"  {f}")

    if failed:
        failed_log = os.path.join(output_dir, "failed.txt")
        os.makedirs(output_dir, exist_ok=True)
        with open(failed_log, "w") as fp:
            fp.write("\n".join(failed))
        print(f"Failed list saved to: {failed_log}")


def main():
    parser = argparse.ArgumentParser(description="Step 3: Batch 3D editing for Edit3D-Bench")
    parser.add_argument(
        "--gt_root",
        type=str,
        default="/cache/wangxinxing/huggingface/hub/datasets--huanngzh--Edit3D-Bench/snapshots/7ad25a53dd19e6273e9e204862fed64cb11bba33/data",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/cache/wangxinxing/data/temp/vox_hammer_predictions",
    )
    parser.add_argument(
        "--render_cache",
        type=str,
        default="/cache/wangxinxing/data/temp/renders",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=["GSO", "PartObjaverse-Tiny"],
    )
    parser.add_argument("--skip_existing", action="store_true", default=True)
    parser.add_argument("--no_skip_existing", dest="skip_existing", action="store_false")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--soft_mask", action="store_true", help="Use dilation + Gaussian falloff soft mask for ST latent replacement")
    parser.add_argument("--soft_mask_dilation", type=int, default=2, help="3D dilation radius (in voxels) for soft mask")
    parser.add_argument("--soft_mask_sigma", type=float, default=1.0, help="3D Gaussian sigma (in voxels) for soft mask")
    parser.add_argument("--slat_soft_mask", action="store_true", help="Use dilation + Gaussian falloff soft mask for SLAT latent/source feature blending")
    parser.add_argument("--slat_soft_mask_dilation", type=int, default=2, help="3D dilation radius (in voxels) for SLAT soft mask")
    parser.add_argument("--slat_soft_mask_sigma", type=float, default=1.0, help="3D Gaussian sigma (in voxels) for SLAT soft mask")
    args = parser.parse_args()

    set_seed(args.seed)

    print("Loading pipeline...")
    pipeline = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
    pipeline.cuda()
    print("Pipeline loaded.")

    run_batch_edit(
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
