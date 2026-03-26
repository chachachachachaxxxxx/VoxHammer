"""
Step 3 baseline: create Edit3D-Bench prediction data by copying the source model.

This script mirrors the directory layout produced by ``batch_step3_edit.py``,
but it does not run editing. For each object and prompt, it copies:

    {gt_root}/{dataset}/{object_name}/source_model/model.glb

to:

    {output_dir}/{dataset}/{object_name}/prompt_{1,2,3}/edit.glb

Usage:
    python batch_step3_copy_source.py \
        --gt_root /cache/wangxinxing/huggingface/hub/datasets--huanngzh--Edit3D-Bench/snapshots/7ad25a53dd19e6273e9e204862fed64cb11bba33/data \
        --output_dir /cache/wangxinxing/data/temp/vox_hammer_predictions \
        [--dataset GSO]
        [--skip_existing]
        [--symlink]
"""

import argparse
import json
import os
import shutil
import time


def copy_or_link(src: str, dst: str, use_symlink: bool):
    if os.path.lexists(dst):
        os.remove(dst)

    if use_symlink:
        os.symlink(os.path.abspath(src), dst)
    else:
        shutil.copy2(src, dst)


def run_batch_copy_source(
    gt_root: str,
    output_dir: str,
    dataset_filter: str | None,
    skip_existing: bool,
    use_symlink: bool,
    limit: int,
):
    metadata_path = os.path.join(gt_root, "metadata.json")
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    if dataset_filter:
        metadata = [m for m in metadata if m["dataset"] == dataset_filter]

    if limit > 0:
        metadata = metadata[:limit]

    total = len(metadata) * 3
    done = 0
    skipped = 0
    failed = []
    batch_start = time.time()

    mode_name = "symlink" if use_symlink else "copy"
    print(f"Total tasks: {total} ({len(metadata)} objects x 3 prompts), mode={mode_name}")

    for entry in metadata:
        dataset = entry["dataset"]
        object_name = entry["source_model"]
        source_glb = os.path.join(gt_root, dataset, object_name, "source_model", "model.glb")

        if not os.path.exists(source_glb):
            print(f"[SKIP] source model not found: {source_glb}")
            for i in range(1, 4):
                failed.append(f"{dataset}/{object_name}/prompt_{i}")
            continue

        for prompt_idx in range(1, 4):
            prompt_key = f"prompt_{prompt_idx}"
            output_glb = os.path.join(output_dir, dataset, object_name, prompt_key, "edit.glb")

            if skip_existing and os.path.exists(output_glb):
                print(f"[SKIP] already exists: {output_glb}")
                done += 1
                skipped += 1
                continue

            os.makedirs(os.path.dirname(output_glb), exist_ok=True)

            print(f"\n[{done + 1}/{total}] {dataset}/{object_name}/{prompt_key}")

            try:
                copy_or_link(source_glb, output_glb, use_symlink=use_symlink)
                done += 1
                print(f"  -> saved: {output_glb}")
            except Exception as e:
                print(f"[ERROR] {dataset}/{object_name}/{prompt_key}: {e}")
                failed.append(f"{dataset}/{object_name}/{prompt_key}")

    total_wall = time.time() - batch_start
    tw_h = int(total_wall // 3600)
    tw_m = int(total_wall % 3600 // 60)
    tw_s = int(total_wall % 60)

    print(f"\n{'=' * 60}")
    print(
        f"Copy-source baseline done. Success: {done}/{total}, "
        f"Skipped: {skipped}, Failed: {len(failed)}, "
        f"Total time: {tw_h:02d}:{tw_m:02d}:{tw_s:02d}"
    )
    if failed:
        print("Failed tasks:")
        for item in failed:
            print(f"  {item}")

        failed_log = os.path.join(output_dir, "failed.txt")
        os.makedirs(output_dir, exist_ok=True)
        with open(failed_log, "w", encoding="utf-8") as fp:
            fp.write("\n".join(failed))
        print(f"Failed list saved to: {failed_log}")


def main():
    parser = argparse.ArgumentParser(
        description="Create Edit3D-Bench predictions by copying source_model/model.glb"
    )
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
        default=None,
        help="Unused. Kept only for CLI compatibility with batch_step3_edit.py",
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
        help="Unused. Kept only for CLI compatibility with batch_step3_edit.py",
    )
    parser.add_argument(
        "--symlink",
        action="store_true",
        help="Create symlinks instead of copying files",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only process the first N objects (default: 0 means all)",
    )
    args = parser.parse_args()

    run_batch_copy_source(
        gt_root=args.gt_root,
        output_dir=args.output_dir,
        dataset_filter=args.dataset,
        skip_existing=args.skip_existing,
        use_symlink=args.symlink,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
