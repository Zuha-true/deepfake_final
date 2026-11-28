# Model card: image deepfake detector (ChatGPT-generated faces)

**Model:** CLIP ViT-L/14 + logistic regression (5-crop @224)
**Created:** 2026-11-28 17:58:21  |  **Seed:** 42  |  **Format:** clip_lr (numpy weights + openai/clip-vit-large-patch14)

## Intended use and scope
Classifies a single image as FAKE / REAL / UNCERTAIN (fake = ChatGPT-style generated people). It is a university-project model trained on a few hundred images. It is **not** a general deepfake detector and must not be used for forensic or accusatory decisions.

## Data
| source    |   test |   train |   val |   All |
|:----------|-------:|--------:|------:|------:|
| fake      |     26 |     123 |    27 |   176 |
| real_ffhq |     16 |      77 |    17 |   110 |
| All       |     42 |     200 |    44 |   286 |

Fakes: 176 ChatGPT-generated images of non-existent people. Real: FFHQ (110; source: HF mirror marcosv/ffhq-dataset) and own photos (0).
Preprocessing (identical for all): EXIF-rotate, RGB, shorter side -> 512, centre-crop 512x512, JPEG q95. Near-duplicates removed (pHash distance <= 4): 1 images. Split 70/15/15 stratified by source, grouped by generation batch when filenames allowed it.

## Method
Input pipeline: 5-crop @224. Candidates compared on validation: A_resize, A_fivecrop, B_resize, B_fivecrop, C_resize, C_fivecrop. Selection by validation ROC-AUC; threshold 0.504 chosen on validation (balanced accuracy); UNCERTAIN when P(fake) is within +-0.10 of the threshold ([0.40, 0.60]).
Training: mild augmentation (flip, colour jitter, random JPEG q60-100, down/up-scale, rare blur, crops), label smoothing 0.1, class-balanced sampling, early stopping on validation AUC (fine-tuned models).

## Validation (used for all tuning)
| model      | description                                            |   val_auc |   val_logloss |   val_bal_acc_at_best_thr |   val_acc_at_0_5 |   train_seconds |
|:-----------|:-------------------------------------------------------|----------:|--------------:|--------------------------:|-----------------:|----------------:|
| A_fivecrop | CLIP ViT-L/14 + logistic regression (5-crop @224)      |     1     |         0.005 |                     1     |            1     |              47 |
| A_resize   | CLIP ViT-L/14 + logistic regression (whole image @224) |     1     |         0.006 |                     1     |            1     |              29 |
| C_fivecrop | ConvNeXt-Tiny fine-tuned (5-crop @224)                 |     0.989 |         0.272 |                     0.944 |            0.909 |              51 |
| C_resize   | ConvNeXt-Tiny fine-tuned (whole image @224)            |     0.976 |         0.255 |                     0.952 |            0.955 |              61 |
| B_fivecrop | Deep-Fake-Detector-v2 fine-tuned (5-crop @224)         |     0.967 |         0.508 |                     0.926 |            0.886 |              56 |
| B_resize   | Deep-Fake-Detector-v2 fine-tuned (whole image @224)    |     0.937 |         0.506 |                     0.859 |            0.841 |              64 |

## Test results (n = 42, scored once; brackets = bootstrap 95% CI)
| system | accuracy | precision | recall | F1 | ROC-AUC | false-positive rate |
|---|---|---|---|---|---|---|
| OUR MODEL | 1.000 [1.00-1.00] | 1.000 | 1.000 | 1.000 | 1.000 [1.00-1.00] | 0.000 [0.00-0.00] |
| Deep-Fake-Detector-v2 (prithivMLmods) | 0.500 [0.36-0.64] | 0.571 | 0.769 | 0.656 | 0.493 [0.32-0.68] | 0.938 [0.79-1.00] |
| deepfake_vs_real_image_detection (dima806) | 0.500 [0.33-0.64] | 0.667 | 0.385 | 0.488 | 0.440 [0.27-0.62] | 0.312 [0.08-0.56] |

Baselines use their own default 0.5 threshold on the same preprocessed test images.

Per source (our model):
| source    |   n |   flagged as FAKE |   rate | 95% CI (Wilson)   | meaning             |   verdict FAKE |   verdict UNCERTAIN |   verdict REAL |
|:----------|----:|------------------:|-------:|:------------------|:--------------------|---------------:|--------------------:|---------------:|
| fake      |  26 |                26 |      1 | 0.87-1.00         | recall on fakes     |             26 |                   0 |              0 |
| real_ffhq |  16 |                 0 |      0 | 0.00-0.19         | FALSE-POSITIVE rate |              0 |                   0 |             16 |

UNCERTAIN band: 0 of 42 test images abstained; accuracy on committed verdicts 1.000.

## Out-of-distribution check
Not run (no files in ood/).

## Limitations
- Very small dataset; confidence intervals are wide and validation-based choices are noisy.
- Fakes come from one generator (ChatGPT image generation). Other generators (Midjourney, Stable Diffusion, Flux, face swaps, video deepfakes) are untested unless shown in the OOD section.
- Real images are mostly FFHQ (a 2019 dataset of Flickr portraits); a model can confuse "photo style / composition" with "real". No real_other photos were used.
- Centre-crop to 512 cuts heads/feet of full-body images; re-compression and resizing in the wild may weaken generation artifacts.
- The baselines were not trained for this data, so beating them on this test set shows the benefit of in-domain fine-tuning, not general superiority.
