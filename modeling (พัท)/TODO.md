# TODO — modeling (พัท)

**Criterion:** Component 2, Data Science (the models behind the analysis); also "technical quality".

## Status

- [x] 450 hand labels (`labels/labels.csv`)
- [x] 7 classifiers compared on the same 90-label holdout; fine-tuned CLIP ViT-B/16 chosen
      (heavy-truck precision 0.65 / recall 0.69)
- [x] GPU training script for the RTX 3090 (`train_gpu.py`, data prep `prep_gpu_data.py`)
- [x] Weights published: GitHub Release `models-v1`, fetched by `bash models/download.sh`
- [x] Model card (`MODEL.md`)
- [x] Camera-grouped 5-fold CV and day/night split for the baseline and frozen CLIP + linear classifier
      (`analysis (พัท)/evaluation/`)

## Remaining

- [ ] Optional: 5-fold CV of the full fine-tuning recipe (`analysis (พัท)/evaluation/train_clip_folds.py`, needs the
      RTX 3090); until then quote the holdout numbers with the caveat in `MODEL.md`
- [ ] Optional: label 1,000+ more crops (VLM-assisted, then human-checked) and retrain to raise precision
