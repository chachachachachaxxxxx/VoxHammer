BASE=/cache/wangxinxing/data/temp/vox_hammer_predictions_soft

for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python render.py \
    --base_dir "$BASE" \
    --num_shards 4 \
    --shard_id $i \
    --quiet_blender \
    > "render_$i.log" 2>&1 &
done
wait