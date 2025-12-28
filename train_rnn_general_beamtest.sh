source /mnt/data/250010236/anaconda3/bin/activate


# python /mnt/data/250010236/Project/train_rnn.py \
#  --train /mnt/data/250010236/Project/data/nlp_proj/train_100k.jsonl \
#  --valid /mnt/data/250010236/Project/data/nlp_proj/valid.jsonl \
#  --save_dir /mnt/data/250010236/Project/runs/rnn_bs512_epo30_general \
#  --batch_size 512\
#  --epochs 30 --alignment general

python /mnt/data/250010236/Project/eval_test_bleu.py \
  --test_jsonl /mnt/data/250010236/Project/data/nlp_proj/test.jsonl \
  --ref_key en --ckpt /mnt/data/250010236/Project/runs/rnn_bs512_epo30_general/best.pt \
  --decode beam


