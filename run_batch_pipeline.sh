#!/usr/bin/env bash
# Batch pipeline for Edit3D-Bench: render -> feature -> edit
#
# Usage:
#   bash run_batch_pipeline.sh [options]
#
# Options:
#   --gt_root       Path to Edit3D-Bench data root
#   --output_dir    Output directory for edit.glb results
#   --render_cache  Cache directory for intermediate render files
#   --dataset       Only process one dataset subset (GSO or PartObjaverse-Tiny)
#   --seed          Base random seed (default: 42)
#   --no_skip       Re-run even if outputs already exist

set -e

# ---------- defaults ----------
GT_ROOT="/cache/wangxinxing/huggingface/hub/datasets--huanngzh--Edit3D-Bench/snapshots/7ad25a53dd19e6273e9e204862fed64cb11bba33/data"
OUTPUT_DIR="/cache/wangxinxing/data/temp/vox_hammer_predictions_soft"
RENDER_CACHE="/cache/wangxinxing/data/temp/renders"
DATASET=""
SEED=42
SKIP_FLAG="--skip_existing"
NO_SKIP_FLAG="--no_skip_existing"

# ---------- parse args ----------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gt_root)      GT_ROOT="$2";      shift 2 ;;
        --output_dir)   OUTPUT_DIR="$2";   shift 2 ;;
        --render_cache) RENDER_CACHE="$2"; shift 2 ;;
        --dataset)      DATASET="$2";      shift 2 ;;
        --seed)         SEED="$2";         shift 2 ;;
        --no_skip)      SKIP_FLAG="--no_skip_existing"; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

DATASET_ARG=""
if [[ -n "$DATASET" ]]; then
    DATASET_ARG="--dataset $DATASET"
fi

echo "========================================================"
echo "  Edit3D-Bench Batch Pipeline"
echo "========================================================"
echo "  gt_root      : $GT_ROOT"
echo "  output_dir   : $OUTPUT_DIR"
echo "  render_cache : $RENDER_CACHE"
echo "  dataset      : ${DATASET:-all}"
echo "  seed         : $SEED"
echo "  skip_existing: $SKIP_FLAG"
echo "========================================================"

# ---------- Step 1: Render ----------
echo ""
echo "[Pipeline] STEP 1/3 - Batch Rendering"
echo "--------------------------------------------------------"
# python batch_step1_render.py \
#     --gt_root "$GT_ROOT" \
#     --render_cache "$RENDER_CACHE" \
#     $DATASET_ARG \
#     $SKIP_FLAG

echo ""
echo "[Pipeline] STEP 1/3 - Rendering complete."

# ---------- Step 2: Feature ----------
echo ""
echo "[Pipeline] STEP 2/3 - Batch Feature Extraction"
echo "--------------------------------------------------------"
# python batch_step2_feature.py \
#     --gt_root "$GT_ROOT" \
#     --render_cache "$RENDER_CACHE" \
#     $DATASET_ARG \
#     $SKIP_FLAG

echo ""
echo "[Pipeline] STEP 2/3 - Feature extraction complete."

# ---------- Step 3: Edit ----------
echo ""
echo "[Pipeline] STEP 3/3 - Batch 3D Editing"
echo "--------------------------------------------------------"
# VOXHAMMER_DEBUG_COORDS=1 
python batch_step3_edit.py \
    --gt_root "$GT_ROOT" \
    --output_dir "$OUTPUT_DIR" \
    --render_cache "$RENDER_CACHE" \
    --seed "$SEED" \
    $DATASET_ARG \
    $SKIP_FLAG \
    --soft_mask \
    --slat_soft_mask

# python batch_step3_copy_source.py \
#   --gt_root /cache/wangxinxing/huggingface/hub/datasets--huanngzh--Edit3D-Bench/snapshots/7ad25a53dd19e6273e9e204862fed64cb11bba33/data \
#   --output_dir /cache/wangxinxing/data/temp/gt_copy 

echo ""
echo "[Pipeline] STEP 3/3 - Editing complete."
echo ""
echo "========================================================"
echo "  All steps finished!"
echo "  Results saved to: $OUTPUT_DIR"
echo "========================================================"


# python visualize_coords.py \
#     --debug_dir /cache/wangxinxing/data/temp/renders/GSO/3D_Dollhouse_TablePurple/prompt_3/debug_coords