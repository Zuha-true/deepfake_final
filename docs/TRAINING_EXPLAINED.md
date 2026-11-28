# How the detector was built, and how to explain it

## One-paragraph version
We collected 177 ChatGPT-generated faces and 110 real FFHQ photos, applied the same preprocessing to both so file
format could not give the answer away, split them 70/15/15 without leaking near-copies, extracted features with a
frozen CLIP ViT-L/14, trained a regularised logistic regression on those features, chose every setting on the
validation set only, and scored the test set once. We compared it against two public detectors on the same test images.

## 1. Problem
Public Hugging Face detectors were trained on older fakes and fail on ChatGPT images. Result on our test set: both
scored accuracy 0.500 (chance), with false-positive rates of 0.94 and 0.31 on real photos.

## 2. Data
- Fakes: 177 files in `fake/` (the notebook expected 199).
- Reals: 110 FFHQ faces streamed from a Hugging Face mirror (only images >= 512 px accepted, so we never upscale
  small real images, which would create a "blur = real" shortcut).
- `real_extra/` (own varied real photos) was empty, which is the biggest weakness.

## 3. Dataset audit (shortcut check)
A model can cheat by using file format, size, EXIF metadata, JPEG quality or a C2PA tag instead of the face.
We recorded these per image and trained a one-split decision stump on each property with cross-validation. A property
with balanced accuracy >= 0.90 is flagged as a shortcut.

## 4. Identical preprocessing (removes shortcuts)
`preprocess_512`: fix EXIF rotation -> convert to RGB (transparency on white) -> shorter side to 512 (Lanczos) ->
centre-crop 512x512 -> one JPEG quality-95 save. Both classes go through exactly this, so format, size, mode and
metadata are identical. The same function is used in the app, so inference matches evaluation.

## 5. Near-duplicate removal
64-bit perceptual hash (pHash). Images within Hamming distance <= 4 are duplicates; one is kept. A picture labelled both
real and fake would be dropped. Reason: copies in both train and test would inflate the score.

## 6. Grouped, stratified 70/15/15 split
- Stratified by source (fake / FFHQ / own real) so every split has the same mix.
- Grouped: fakes made within 10 minutes (timestamp in the filename) form one "generation batch" and stay in the same
  split, so near-siblings cannot leak from train into test.
- Fixed seed 42 so it is reproducible. Test fold is not touched until the end.

## 7. Models compared (all on the identical split, chosen on validation only)
- A: frozen CLIP ViT-L/14 embeddings + logistic regression. CLIP was trained on hundreds of millions of image-text
  pairs; a linear probe on its features is a known way to detect images from generators it never saw. With ~200
  training images, a linear model on frozen features overfits far less than fine-tuning. Regularisation strength C was
  searched over 11 values (1e-4 to 10) by validation ROC-AUC. Class-balanced weights. Features are standardised
  (StandardScaler). Training used the clean images plus 2 augmented copies.
- B: Deep-Fake-Detector-v2 (ViT-B/16) fine-tuned: new 2-class head, only the head, final layer-norm and last 3
  transformer blocks trained.
- C: ConvNeXt-Tiny fine-tuned (last stage only). A convolutional contrast to the transformer.
- Two input pipelines each: "resize" (whole 512 image squeezed to 224) vs "5-crop" (4 corners + centre crop at native
  resolution, probabilities averaged). 5-crop keeps fine pixel-level artefacts that resizing blurs away.
- Winner by validation ROC-AUC (ties by log-loss): A with the 5-crop pipeline.

## 8. Training techniques (for B and C; A uses the augmentation and balancing ideas)
- Transfer learning: start from pretrained weights instead of random.
- Partial fine-tuning (freezing): most weights frozen so ~140 images cannot be memorised.
- Discriminative learning rates: backbone 3e-5, new head 3e-4 (head starts random so it learns 10x faster).
- AdamW, weight decay 0.05, warm-up for one epoch then cosine decay, gradient clipping at 1.0.
- Label smoothing 0.1 (stops over-confident outputs), class-balanced sampling (fake 123 vs real 77 in train).
- Mixed precision (fp16) on the T4 for speed and memory.
- Early stopping on validation ROC-AUC, patience 4, max 12 epochs, restore the best epoch.
- Augmentation (training only): horizontal flip, mild colour jitter, random down/up-scaling, rare blur, random JPEG
  quality 60-100, random-resized crop. This teaches robustness to compression and resizing seen in the real world.

## 9. Threshold and the UNCERTAIN band
- The model outputs P(fake). The threshold (0.50 here) is picked on validation to maximise balanced accuracy.
- The UNCERTAIN band is threshold +- band (0.10): P >= 0.60 -> FAKE, P <= 0.40 -> REAL, between -> UNCERTAIN.
- Purpose: a score of 0.52 is a coin flip. Forcing a verdict there turns a coin flip into a confident-sounding
  accusation. Abstaining trades coverage for accuracy: fewer images get a verdict, but the verdicts given are more
  reliable. It is "selective prediction" (reject option).
- Band 0 = never abstain. Larger band = more UNCERTAIN, fewer mistakes among committed verdicts.
- Scores are uncalibrated, so a P(fake) of 0.9 does not mean "90% likely fake".

## 10. Evaluation rules
- Test set scored once, after all choices were frozen (no peeking, no tuning on test).
- Bootstrap 95% confidence intervals (2000 resamples) because the test set is only 42 images.
- Metrics: accuracy, ROC-AUC (threshold-free ranking quality), recall on fakes, false-positive rate on real photos
  (accusing a real photo is the costly error), and the share of UNCERTAIN verdicts.
- Per-source check (FFHQ vs own photos) and an out-of-distribution set were designed in; OOD was not run (no images).

## 11. Result and honest reading
Test (n=42): accuracy 1.000, ROC-AUC 1.000, recall 1.000, FPR 0.000. Base detectors: 0.500 accuracy.
Why not to over-claim: tiny test set; all reals are FFHQ portraits, so the model might partly learn "FFHQ style = real";
one generator only; no OOD test; validation set (44) is small so the A/B/C ranking is within noise.
Say: "It clearly beats the old detectors on our data, but it is a proof of concept, not a proven general detector."

## Likely questions
- Why CLIP + logistic regression instead of fine-tuning? Tiny data; a linear probe on strong frozen features overfits less.
- Why 5 crops? Keeps native-resolution artefacts; averaging 5 views is more stable.
- How do you know it is not a shortcut? Audit + identical preprocessing; but FFHQ-only reals remain a risk, hence OOD test.
- Why is the test accuracy 100% and do you trust it? Not fully: 42 images, narrow data; CI and caveats reported.
- What does UNCERTAIN mean? Score within +-0.10 of the threshold: model abstains.
