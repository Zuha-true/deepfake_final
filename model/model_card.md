# Model card: image deepfake detector (ChatGPT-generated faces)

**Model:** CLIP ViT-L/14 + logistic regression (whole image @224)
**Created:** 2026-12-25 19:32:19  |  **Seed:** 42  |  **Format:** clip_lr (numpy weights + openai/clip-vit-large-patch14)

## Intended use and scope
Classifies a single image as FAKE / REAL / UNCERTAIN (fake = ChatGPT-style generated people). It is a university-project model trained on a few hundred images. It is **not** a general deepfake detector and must not be used for forensic or accusatory decisions.

## Data
| source     |   test |   train |   val |   All |
|:-----------|-------:|--------:|------:|------:|
| fake       |     55 |     256 |    55 |   366 |
| real_ffhq  |     16 |      77 |    17 |   110 |
| real_other |     14 |      64 |    14 |    92 |
| All        |     85 |     397 |    86 |   568 |

Fakes: 366 ChatGPT-generated images of non-existent people. Real: FFHQ (110; source: already in real_ffhq/) and own photos (92).
Preprocessing (identical for all): EXIF-rotate, RGB, shorter side -> 512, centre-crop 512x512, JPEG q95. Near-duplicates removed (pHash distance <= 4): 1 images. Split 70/15/15 stratified by source, grouped by generation batch when filenames allowed it.

## Method
Input pipeline: whole image @224. Candidates compared on validation: A_resize, A_fivecrop, B_resize, B_fivecrop, C_resize, C_fivecrop. Selection by validation ROC-AUC; threshold 0.467 chosen on validation (balanced accuracy); UNCERTAIN when P(fake) is within +-0.10 of the threshold ([0.37, 0.57]).
Training: mild augmentation (flip, colour jitter, random JPEG q60-100, down/up-scale, rare blur, crops), label smoothing 0.1, class-balanced sampling, early stopping on validation AUC (fine-tuned models).

## Validation (used for all tuning)
| model      | description                                            |   val_auc |   val_logloss |   val_bal_acc_at_best_thr |   val_acc_at_0_5 |   train_seconds |
|:-----------|:-------------------------------------------------------|----------:|--------------:|--------------------------:|-----------------:|----------------:|
| A_resize   | CLIP ViT-L/14 + logistic regression (whole image @224) |     1     |         0.004 |                     1     |            1     |              30 |
| A_fivecrop | CLIP ViT-L/14 + logistic regression (5-crop @224)      |     1     |         0.013 |                     1     |            1     |              90 |
| C_resize   | ConvNeXt-Tiny fine-tuned (whole image @224)            |     0.999 |         0.153 |                     0.991 |            0.977 |             106 |
| B_resize   | Deep-Fake-Detector-v2 fine-tuned (whole image @224)    |     0.989 |         0.417 |                     0.966 |            0.895 |             108 |
| C_fivecrop | ConvNeXt-Tiny fine-tuned (5-crop @224)                 |     0.974 |         0.323 |                     0.922 |            0.872 |              88 |
| B_fivecrop | Deep-Fake-Detector-v2 fine-tuned (5-crop @224)         |     0.974 |         0.485 |                     0.957 |            0.895 |              95 |

## Test results (n = 85, scored once; brackets = bootstrap 95% CI)
| system | accuracy | precision | recall | F1 | ROC-AUC | false-positive rate |
|---|---|---|---|---|---|---|
| OUR MODEL | 0.988 [0.96-1.00] | 0.982 | 1.000 | 0.991 | 1.000 [1.00-1.00] | 0.033 [0.00-0.10] |
| Deep-Fake-Detector-v2 (prithivMLmods) | 0.624 [0.52-0.72] | 0.658 | 0.873 | 0.750 | 0.655 [0.53-0.77] | 0.833 [0.69-0.96] |
| deepfake_vs_real_image_detection (dima806) | 0.353 [0.26-0.46] | 0.500 | 0.145 | 0.225 | 0.272 [0.18-0.38] | 0.267 [0.12-0.42] |

Baselines use their own default 0.5 threshold on the same preprocessed test images.

Per source (our model):
| source     |   n |   flagged as FAKE |   rate | 95% CI (Wilson)   | meaning             |   verdict FAKE |   verdict UNCERTAIN |   verdict REAL |
|:-----------|----:|------------------:|-------:|:------------------|:--------------------|---------------:|--------------------:|---------------:|
| fake       |  55 |                55 |  1     | 0.93-1.00         | recall on fakes     |             55 |                   0 |              0 |
| real_ffhq  |  16 |                 1 |  0.062 | 0.01-0.28         | FALSE-POSITIVE rate |              1 |                   0 |             15 |
| real_other |  14 |                 0 |  0     | 0.00-0.22         | FALSE-POSITIVE rate |              0 |                   0 |             14 |

UNCERTAIN band: 0 of 85 test images abstained; accuracy on committed verdicts 0.988.

## Out-of-distribution check
Not run (no files in ood/).

## Limitations
- Very small dataset; confidence intervals are wide and validation-based choices are noisy.
- Fakes come from one generator (ChatGPT image generation). Other generators (Midjourney, Stable Diffusion, Flux, face swaps, video deepfakes) are untested unless shown in the OOD section.
- Real images are mostly FFHQ (a 2019 dataset of Flickr portraits); a model can confuse "photo style / composition" with "real". Own photos reduce but do not remove this risk.
- Centre-crop to 512 cuts heads/feet of full-body images; re-compression and resizing in the wild may weaken generation artifacts.
- The baselines were not trained for this data, so beating them on this test set shows the benefit of in-domain fine-tuning, not general superiority.
