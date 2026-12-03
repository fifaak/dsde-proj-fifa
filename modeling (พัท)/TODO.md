# TODO — modeling (พัท)

**Criterion:** Component 2, Data Science (the models behind the analysis); also "technical quality".

## Status

- [x] 450 hand labels (`labels/labels.csv`)
- [x] 7 classifiers compared on the same 90-label holdout; fine-tuned CLIP ViT-B/16 chosen
      (0.65 / 0.69 on its own holdout; 0.51 precision on a fresh sample of its reported violations)
- [x] CUDA GPU training script (`train_gpu.py`, data prep `prep_gpu_data.py`)
- [x] Weights published: GitHub Release `models-v1`, fetched by `bash models/download.sh`
- [x] Model card (`MODEL.md`)
- [x] Fresh 500-crop evaluation (`eval500/`), small-model search and the DINOv2-S head (`small500/`), swapped into the pipeline;
      0.78 precision (CI 0.64–0.87) on 150 random reported violations (`eval150/`)
- [x] Camera-grouped 5-fold CV and day/night split for the baseline and frozen CLIP + linear classifier
      (`analysis (พัท)/evaluation/`)

## Left open (optional)

- [ ] Optional: 5-fold CV of the full fine-tuning recipe (`analysis (พัท)/evaluation/train_clip_folds.py`, needs a
      CUDA GPU); until then quote the holdout numbers with the caveat in `MODEL.md`
- [ ] Optional: label 1,000+ more crops (VLM-assisted, then human-checked) and retrain to raise precision
