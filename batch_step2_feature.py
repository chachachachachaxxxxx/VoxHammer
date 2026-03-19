"""
Step 2: Batch feature extraction for all rendered models in Edit3D-Bench.

Usage:
    python batch_step2_feature.py \
        --gt_root /cache/wangxinxing/huggingface/hub/datasets--huanngzh--Edit3D-Bench/snapshots/7ad25a53dd19e6273e9e204862fed64cb11bba33/data \
        --render_cache /cache/wangxinxing/data/temp/renders \
        [--dataset GSO]
        [--skip_existing]
"""

import os
import json
import argparse
import traceback

from inference import run_feature_extraction


def run_batch_feature(
    gt_root: str,
    render_cache: str,
    dataset_filter: str | None,
    skip_existing: bool,
):
    metadata_path = os.path.join(gt_root, "metadata.json")
    with open(metadata_path) as f:
        metadata = json.load(f)

    if dataset_filter:
        metadata = [m for m in metadata if m["dataset"] == dataset_filter]

    total = len(metadata)
    done = 0
    failed = []

    print(f"Total objects for feature extraction: {total}")

    for entry in metadata:
        dataset = entry["dataset"]
        object_name = entry["source_model"]

        shared_render_dir = os.path.join(render_cache, dataset, object_name)
        transforms_file = os.path.join(shared_render_dir, "transforms.json")
        if not os.path.exists(transforms_file):
            print(f"[SKIP] render not found (run step1 first): {shared_render_dir}")
            continue

        features_path = os.path.join(shared_render_dir, "features.npz")
        if skip_existing and os.path.exists(features_path):
            print(f"[SKIP] features already exist: {features_path}")
            done += 1
            continue

        print(f"\n[{done+1}/{total}] Extracting features: {dataset}/{object_name}")
        try:
            run_feature_extraction(shared_render_dir)
            done += 1
            print(f"  -> done: {features_path}")
        except Exception as e:
            print(f"[ERROR] {dataset}/{object_name}: {e}")
            traceback.print_exc()
            failed.append(f"{dataset}/{object_name}")

    print(f"\n{'='*60}")
    print(f"Step 2 done. Success: {done}/{total}, Failed: {len(failed)}")
    if failed:
        print("Failed objects:")
        for f in failed:
            print(f"  {f}")

    if failed:
        failed_log = os.path.join(render_cache, "failed_feature.txt")
        with open(failed_log, "w") as fp:
            fp.write("\n".join(failed))
        print(f"Failed list saved to: {failed_log}")


def main():
    parser = argparse.ArgumentParser(description="Step 2: Batch feature extraction for Edit3D-Bench")
    parser.add_argument(
        "--gt_root",
        type=str,
        default="/cache/wangxinxing/huggingface/hub/datasets--huanngzh--Edit3D-Bench/snapshots/7ad25a53dd19e6273e9e204862fed64cb11bba33/data",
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
    args = parser.parse_args()

    run_batch_feature(
        gt_root=args.gt_root,
        render_cache=args.render_cache,
        dataset_filter=args.dataset,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
