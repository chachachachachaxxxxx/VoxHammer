"""
Step 1: Batch rendering for all models in Edit3D-Bench.

Usage:
    python batch_step1_render.py \
        --gt_root /cache/wangxinxing/huggingface/hub/datasets--huanngzh--Edit3D-Bench/snapshots/7ad25a53dd19e6273e9e204862fed64cb11bba33/data \
        --render_cache /cache/wangxinxing/data/temp/renders \
        [--dataset GSO]
        [--skip_existing]
"""

import os
import json
import argparse
import traceback


from inference import run_3d_rendering


def run_batch_render(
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

    print(f"Total objects to render: {total}")

    for entry in metadata:
        dataset = entry["dataset"]
        object_name = entry["source_model"]

        input_model = os.path.join(gt_root, dataset, object_name, "source_model", "model.glb")
        if not os.path.exists(input_model):
            print(f"[SKIP] source model not found: {input_model}")
            continue

        shared_render_dir = os.path.join(render_cache, dataset, object_name)
        os.makedirs(shared_render_dir, exist_ok=True)

        transforms_file = os.path.join(shared_render_dir, "transforms.json")
        mesh_file = os.path.join(shared_render_dir, "mesh.ply")
        if skip_existing and os.path.exists(transforms_file) and os.path.exists(mesh_file):
            print(f"[SKIP] render already exists: {shared_render_dir}")
            done += 1
            continue

        print(f"\n[{done+1}/{total}] Rendering {dataset}/{object_name}")
        try:
            run_3d_rendering(input_model, shared_render_dir)
            done += 1
            print(f"  -> done: {shared_render_dir}")
        except Exception as e:
            print(f"[ERROR] {dataset}/{object_name}: {e}")
            traceback.print_exc()
            failed.append(f"{dataset}/{object_name}")

    print(f"\n{'='*60}")
    print(f"Step 1 done. Success: {done}/{total}, Failed: {len(failed)}")
    if failed:
        print("Failed objects:")
        for f in failed:
            print(f"  {f}")

    if failed:
        failed_log = os.path.join(render_cache, "failed_render.txt")
        with open(failed_log, "w") as fp:
            fp.write("\n".join(failed))
        print(f"Failed list saved to: {failed_log}")


def main():
    parser = argparse.ArgumentParser(description="Step 1: Batch rendering for Edit3D-Bench")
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

    run_batch_render(
        gt_root=args.gt_root,
        render_cache=args.render_cache,
        dataset_filter=args.dataset,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
