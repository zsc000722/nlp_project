source /mnt/data/250010236/anaconda3/bin/activate

python /mnt/data/250010236/Project/eval_t5.py \
  --test_jsonl /mnt/data/250010236/Project/data/nlp_proj/test.jsonl \
  --model_dir /mnt/data/250010236/Project/runs/t5_base_mt/checkpoint-25000 \
  --src_key zh \
  --ref_key en \
  --decode greedy \
  --out_pred /mnt/data/250010236/Project/runs/t5_base_mt/test_pred_t5_ckpt25000.jsonl
