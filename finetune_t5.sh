source /mnt/data/250010236/anaconda3/bin/activate

export HF_HOME=/mnt/data/250010236/Project/hf_cache
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

python /mnt/data/250010236/Project/finetune_t5.py \
    --train /mnt/data/250010236/Project/data/nlp_proj/train_100k.jsonl \
    --valid /mnt/data/250010236/Project/data/nlp_proj/valid.jsonl \
    --save_dir /mnt/data/250010236/Project/runs/t5_base_mt \
    --model_name /mnt/data/250010236/Project/hf_cache \
    --src_key zh \
    --tgt_key en \
    --batch_size 8 \
    --lr 5e-5 \
    --epochs 3
    # --model_name google-t5/t5-base \

python /mnt/data/250010236/Project/eval_t5.py \
  --test_jsonl /mnt/data/250010236/Project/data/nlp_proj/test.jsonl \
  --model_dir /mnt/data/250010236/Project/runs/t5_base_mt/checkpoint-37500 \
  --src_key zh \
  --ref_key en \
  --decode greedy \
  --out_pred /mnt/data/250010236/Project/runs/t5_base_mt/test_pred_t5_ckpt37500.jsonl