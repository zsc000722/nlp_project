
source /mnt/data/250010236/anaconda3/bin/activate


python /mnt/data/250010236/Project/train_transformer.py \
 --train /mnt/data/250010236/Project/data/nlp_proj/train_100k.jsonl \
 --valid /mnt/data/250010236/Project/data/nlp_proj/valid.jsonl \
 --save_dir /mnt/data/250010236/Project/runs/transformer_bs512_epo30 \
 --batch_size 512\
 --epochs 30

python /mnt/data/250010236/Project/eval_test_bleu.py \
  --test_jsonl /mnt/data/250010236/Project/data/nlp_proj/test.jsonl \
  --ref_key en --ckpt /mnt/data/250010236/Project/runs/transformer_bs512_epo30/best.pt\
  --model_type transformer --run_dir /mnt/data/250010236/Project/runs/transformer_bs512_epo30
  # --ref_key en --ckpt /mnt/data/250010236/Project/runs/transformer_bs512_epo30/best.pt \



