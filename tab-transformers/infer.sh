#!/bin/bash
# Just embeddings (CLS only)
python infer_tabtx.py --artifact tabtx_out/tabtransformer_best.pt \
  --csv new_data.csv \
  --out_csv cls_embeddings.csv
