# How the image detector was trained, and how to explain it

This document is about the image model. The audio model is a different thing: it was not trained here, it was integrated and then evaluated. Section 11 covers that in short, and `docs/APPROACH.md` has the full story.

The image numbers below come from `model/model_card.md` and `model/metrics.json`, both produced by the training run of 2026-12-25 19:32:19 (seed 42). If anything in this document disagrees with those two files, they are right. The audio numbers in section 11 come from the README and `docs/APPROACH.md`.

## One-paragraph version

We collected 568 images: 366 ChatGPT-generated faces, 110 real FFHQ photos, and 92 real photos of our own. Every image went through the same preprocessing, so file format could not give the answer away. Near-duplicates were removed, then the set was split 70/15/15 into 397 training, 86 validation and 85 test images, stratified by source and grouped by generation batch where the filenames allowed it. We used CLIP ViT-L/14 frozen as a feature extractor and trained a logistic regression on top of its features. Six candidates were compared on the validation set and the best one was chosen there, not on the test set. The test set was scored once: 98.8% accuracy on 85 images, with one real photo wrongly called fake. Two public detectors, run on the same images, scored 62.4% and 35.3%.

## 1. Problem

Public detectors on Hugging Face were trained on older generated images, and they do not hold up on ChatGPT images. On our 85 test images, Deep-Fake-Detector-v2 (prithivMLmods) scored 62.4% and `deepfake_vs_real_image_detection` (dima806) scored 35.3%. The second number is worth reading carefully: answering REAL to every single image would have scored 35.3% too, because dima806 missed 47 of the 55 fakes. It is not a slightly worse detector on this data, it is not detecting these images at all.

## 2. Data

| source | train | val | test | all |
|---|---:|---:|---:|---:|
| fake (ChatGPT) | 256 | 55 | 55 | 366 |
| real, FFHQ | 77 | 17 | 16 | 110 |
| real, our own photos | 64 | 14 | 14 | 92 |
| all | 397 | 86 | 85 | 568 |

- Fakes: 366 ChatGPT-generated images of people who do not exist. One generator only.
- Reals: 110 FFHQ photos (a 2019 dataset of Flickr portraits, already in `real_ffhq/`) and 92 of our own photos, which are more varied in framing, lighting and subject than FFHQ portraits.
- The earlier version of this project had 177 fakes, 110 FFHQ photos and an empty `real_extra/` folder. That is not the data this model was trained on. Section 12 lists the differences.

## 3. Identical preprocessing for both classes

`preprocess_512` in `core.py` does the same thing to every image:

1. Fix EXIF rotation.
2. Convert to RGB, with any transparency flattened onto white.
3. Scale the shorter side to 512 pixels (Lanczos).
4. Centre-crop to 512 by 512.
5. Save as JPEG at quality 95 and load it back.

Then the model sees the whole 512 image resized to 224 by 224.

The point of step 5 is that both classes end up as the same kind of file. Decoding and re-encoding throws away the original format, file size, colour mode, EXIF, and any embedded C2PA tag, so a classifier cannot learn "PNG means fake" or "camera metadata means real" instead of learning faces.

The app calls the same function. `core.py` says it is the same code as section 0.3 of the training notebook, so what is scored in the app is preprocessed exactly like what was scored in evaluation.

## 4. Near-duplicates and the split

- Near-duplicates were removed with a perceptual hash (pHash). Images within a Hamming distance of 4 were treated as copies, and one of each pair was kept. One image was removed in this run. Copies spread across train and test would inflate the score.
- The split is 70/15/15, stratified by source, so each split has the same mix of fake, FFHQ and own photos.
- The split is grouped by generation batch where the filenames allowed it, so images from one generation run stay in the same split. Near-identical siblings cannot sit in training and in test at the same time.
- Seed 42, so the split is reproducible.
- The test split was not looked at until all choices were frozen.

## 5. The model: frozen CLIP plus a logistic regression

- CLIP ViT-L/14 (`openai/clip-vit-large-patch14`) is used as a feature extractor and is never updated. Its weights stay exactly as published.
- The 512 image is resized to 224, and CLIP turns it into one feature vector.
- Those features are standardised with a mean and scale stored in the model file, then a logistic regression maps them to P(fake). The regularisation strength is C = 1.0.
- The trained weights are plain numpy arrays in `model/clip_lr.npz`, and the settings are in `model/detector_config.json`. The app needs numpy and CLIP, not a fine-tuned checkpoint.

Why this shape rather than fine-tuning a big model: with 397 training images, updating a large transformer's weights mostly memorises them. A linear model on strong frozen features has very few parameters, trains in about 30 seconds, and is also what won on validation (section 6). CLIP's features come from hundreds of millions of image-text pairs, so they already describe faces well; the logistic regression only has to find the direction that separates generated faces from photographed ones.

## 6. Six candidates, and how the winner was chosen

Six combinations were trained on the same split and compared on validation only:

- A: CLIP ViT-L/14 features plus logistic regression.
- B: Deep-Fake-Detector-v2 (prithivMLmods), fine-tuned for two classes.
- C: ConvNeXt-Tiny, fine-tuned.

Each of those was run with two input pipelines:

- `resize`: the whole 512 image squeezed to 224 by 224.
- `5-crop`: four corner crops plus a centre crop, all at 224, with the five probabilities averaged. This keeps detail at native resolution, at five times the compute.

Validation results (86 images):

| candidate | what it is | val ROC-AUC | val log loss | val balanced accuracy at its best threshold | val accuracy at 0.5 | train seconds |
|---|---|---:|---:|---:|---:|---:|
| A_resize | CLIP + logistic regression, whole image at 224 | 1.000 | 0.004 | 1.000 | 1.000 | 30 |
| A_fivecrop | CLIP + logistic regression, 5-crop | 1.000 | 0.013 | 1.000 | 1.000 | 90 |
| C_resize | ConvNeXt-Tiny fine-tuned, whole image | 0.999 | 0.153 | 0.991 | 0.977 | 106 |
| B_resize | Deep-Fake-Detector-v2 fine-tuned, whole image | 0.989 | 0.417 | 0.966 | 0.895 | 108 |
| C_fivecrop | ConvNeXt-Tiny fine-tuned, 5-crop | 0.974 | 0.323 | 0.922 | 0.872 | 88 |
| B_fivecrop | Deep-Fake-Detector-v2 fine-tuned, 5-crop | 0.974 | 0.485 | 0.957 | 0.895 | 95 |

The selection rule was validation ROC-AUC. The two CLIP candidates tied at 1.000 there, so the tie went to the lower validation log loss. That is the model that shipped: `A_resize`, recorded in `detector_config.json`.

Worth saying out loud if you are asked: validation could not tell the two CLIP versions apart, and 86 images is not enough to separate 1.000 from 1.000. The tie was settled by a small difference in validation log loss, 0.004 against 0.013. The whole-image pipeline is also three times faster, 30 seconds against 90. Only the shipped model was scored on the test set, so there is no evidence either way about how the 5-crop version would have done there.

## 7. What was actually trained

Only the logistic regression. The CLIP weights were not touched, and there was no fine-tuning of the shipped model. The fine-tuned B and C candidates were trained for the comparison in section 6, and both lost on validation, so neither is part of the detector.

The fine-tuned candidates used the usual small-data precautions: most of the backbone frozen, a new two-class head, early stopping on validation AUC, mild augmentation (flip, colour jitter, random JPEG quality 60 to 100, down and up scaling, rare blur, crops), label smoothing 0.1, and class-balanced sampling. The shipped model has none of those settings, because it has nothing to fine-tune: it is a linear classifier on frozen features with C = 1.0.

## 8. Threshold and the UNCERTAIN band

- The model outputs P(fake). The threshold is 0.4669. It is not 0.5 because it was not fixed in advance: the validation set was scanned for the point with the best balanced accuracy, and 0.4669 is where that landed.
- The UNCERTAIN band is plus or minus 0.10 around the threshold. P(fake) at or above 0.567 is FAKE, at or below 0.367 is REAL, and anything in between is UNCERTAIN. The page shows the cut-offs rounded to 0.37 and 0.57.
- On the 85 test images, no image landed in the band, so every image got a verdict and the accuracy on committed verdicts equals plain accuracy (98.8%).
- The band exists because a score of 0.47 is close to a coin flip. Forcing a verdict there turns a coin flip into a confident-sounding accusation. Abstaining trades coverage for reliability: fewer images get a verdict, but the verdicts given are more trustworthy. The band can be changed in the UI, and setting it to zero never abstains.
- Scores are not calibrated probabilities. P(fake) = 0.9 does not mean "90% likely fake"; it means the model put this image well above its threshold.

## 9. How the test set was used

- The test set was scored once, after every choice was frozen: preprocessing, features, model, threshold, band.
- 95% confidence intervals come from bootstrapping the test set. They are wide because 85 images is small.
- Metrics: accuracy, precision, recall, F1, ROC-AUC, and false-positive rate. The false-positive rate gets its own column because accusing a real photo is the costly error here.
- Results are broken down per source (FFHQ against our own photos), because the two kinds of real image are not equally hard.
- An out-of-distribution test was set up but not run, because `ood/` has no files. The model card says so in the OOD section.

## 10. Results on the test set

85 images: 55 fake, 30 real (16 FFHQ, 14 our own).

| system | accuracy | precision | recall | F1 | ROC-AUC | false-positive rate |
|---|---:|---:|---:|---:|---:|---:|
| our model | 98.8% | 98.2% | 100.0% | 0.991 | 1.000 | 3.3% |
| Deep-Fake-Detector-v2 (prithivMLmods) | 62.4% | 65.8% | 87.3% | 0.750 | 0.655 | 83.3% |
| deepfake_vs_real_image_detection (dima806) | 35.3% | 50.0% | 14.5% | 0.225 | 0.272 | 26.7% |

95% confidence intervals for our model: accuracy 96.5% to 100%, precision 94.2% to 100%, recall 100% to 100%, F1 0.970 to 1.000, false-positive rate 0.0% to 10.3%.

The confusion counts: 55 fakes caught, 0 fakes missed, 29 real photos left alone, 1 real photo called fake. That one was an FFHQ photo. None of the 14 own photos was flagged.

| source | n | flagged FAKE | rate |
|---|---:|---:|---:|
| fake | 55 | 55 | 100% (recall) |
| real, FFHQ | 16 | 1 | 6.2% (false-positive rate) |
| real, our own | 14 | 0 | 0% |

Both baselines were run at their own default 0.5 threshold on the same preprocessed images, with no tuning for this data.

## 11. The audio side: integrated and evaluated, not trained here

The audio model in the app is AASIST4 (`lab260/AASIST4`), a published model: a W2V-BERT 2.0 front end with an 8-branch graph-attention AASIST back end, 581M parameters, released under CC BY-NC 4.0. Its weights are downloaded at first use. Nothing about it was trained in this project.

What was done here was integration and evaluation:

- The app converts an upload to mono 16 kHz, checks it has at least 3 seconds and is not silent, then scores about 4 seconds of it with AASIST4. The model's own published threshold is a logit of -0.8047, which is a fake probability of 0.691, and the app judges at that, not at 0.5.
- On the public `garystafford/deepfake-audio-detection` set (1,866 clips, 933 generated and 933 genuine, English, 16 kHz): 927 of 933 generated clips caught (99.4%), 886 of 933 genuine clips left alone, 47 genuine clips flagged (5.0% false-positive rate), 97.2% accuracy overall, precision 95.2%, recall 99.4%.
- On nine clips from this project (five generated, four genuine) it called all nine correctly.

The audio models that came with the project, a RandomForest on hand-built features and an XLS-R classifier, were removed from this branch because they could not separate real voices from modern generated speech on our own clips: they scored 6 of 8 and 4 of 7, and the fused answer 7 of 8. `docs/APPROACH.md` has those tables and the reasoning. The image model was not affected by any of this.

One line for the exam: the audio result is a borrowed model measured on a public set, not a model we trained. The image result is a model we trained and tested on our own split.

## 12. What changed from the earlier version of this document

The previous version described an earlier run of the project. If you remember those numbers, these are the ones that belong to the model in the app:

| item | earlier version | this model |
|---|---|---|
| data | 177 fakes, 110 FFHQ, `real_extra/` empty | 366 fakes, 110 FFHQ, 92 own photos, 568 total |
| split | 70/15/15 of 287 | 70/15/15 of 568: 397 / 86 / 85 |
| test set | 42 images, 100% accuracy | 85 images, 98.8% accuracy, one real photo wrongly flagged |
| threshold and band | 0.50, band 0.40 to 0.60 | 0.4669, band 0.367 to 0.567 |
| baselines | both at 0.500 (chance) | 62.4% and 35.3% |
| shipped pipeline | 5-crop | whole image at 224 |

The baseline change is the one that matters most for the argument: the older run reported both public detectors at chance, which is not what happened. One is well above chance and one is at the level of always answering REAL. Both are still far below the trained model.

## 13. Honest reading

What the results support: on 85 held-out images from one generator, this model separates ChatGPT faces from FFHQ and our own photos far better than the two public detectors we compared against.

What they do not support:

- 85 test images is small. The accuracy interval runs from 96.5% to 100%, so the true value could sit below the headline 98.8%.
- The fakes come from one generator. Midjourney, Stable Diffusion, Flux, face swaps and video are untested. An OOD set was planned and never run.
- Most real images are FFHQ portraits, so part of what the model learned may be "FFHQ style is real". The 92 own photos reduce that risk but do not remove it. The single mistake was an FFHQ photo, which is consistent with that worry.
- The baselines were not trained for this data, so beating them shows the value of training on the right data, not general superiority.
- Validation is 86 images, and the two CLIP candidates tied at 1.000 there, so the pipeline choice inside the CLIP family was not really decided by validation.
- Centre-cropping to 512 cuts the top and bottom of full-body photos, and re-compression in the wild may weaken the artefacts the features rely on.

A fair one-line summary: it clearly beats the older detectors on our images, but it is a small research demo, not a proven general deepfake detector.

## Likely questions

**Why CLIP plus a logistic regression instead of fine-tuning?** We have 397 training images. Fine-tuning a large transformer on that tends to memorise it. Frozen CLIP features plus a linear model has far fewer parameters, trains in 30 seconds, and it beat both fine-tuned candidates on validation.

**Why is the threshold 0.4669 and not 0.5?** It was chosen on validation to maximise balanced accuracy. The classes are unbalanced (256 fake against 141 real in training), so the best cut is not 0.5.

**Why the UNCERTAIN band?** A score near the threshold is a coin flip, and a confident verdict there would be a confident accusation. The band makes the model abstain instead. On this test set nothing abstained, so it cost nothing in coverage.

**How do you know it is not reading the file format?** Every image, fake and real, goes through the same function: one decode, one 512 centre crop, one JPEG q95 re-encode. Format, size, colour mode and metadata are identical across classes. Near-duplicates were hashed out, and the split keeps generation batches together.

**Is 98.8% real?** It is a real number on 85 images from one generator, scored once. It is not a claim about deepfakes in general. The confidence interval, the single false positive and the untested generators are all in section 13.

**Why does the app show 0.37 to 0.57 when the threshold is 0.4669?** That is the band: threshold plus or minus 0.10, rounded for display. The exact cut-offs are 0.3669 and 0.5669.

**Was the audio model trained here?** No. AASIST4 is a published model that was integrated into the app and evaluated on a public set. The audio models that came with the project were removed because they failed on our own clips. See section 11 and `docs/APPROACH.md`.

**What would you do with more time?** An out-of-distribution set from other generators, a larger and more varied real set (screenshots, group photos, phone camera images), and a second audio set in another language.
