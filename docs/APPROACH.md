# Approach: how the audio detector was built, and what did not work

This is the honest record of the audio side of this project. It says what we tried, what the numbers were, why each attempt failed, and what replaced it. The image model was working before this and is unchanged; everything here is about telling a real voice from a generated one.

The short version: the two audio models that came with the project could not separate real voices from modern generated speech. Swapping in a newer model, AASIST4, fixed that: on a public labelled set of 1,866 clips it caught 927 of 933 generated clips and left 886 of 933 genuine ones alone, which is 97.2% accuracy with a 5% false-positive rate. Combining the old models with each other did not fix anything, and it was never going to. The app now ships AASIST4 alone. The three-model version, including the fused answer, is kept on the `full-three-model-audio` branch for the record.

## 1. The starting point

The project began with two audio models:

- a **RandomForest** trained on 26 hand-built features per one-second window (`model/audio_rf.joblib`);
- an **XLS-R** classifier, `eliya/forensics_0.3B_xlsr_wild_deepfake_classifier`, a wav2vec2-XLS-R-300M backbone with a deepfake head.

Both were reported as working. Neither had been tested on speech from a generator newer than its training data. The image model, by contrast, had a proper test set: 85 held-out images, 98.8% accuracy. Audio had nothing comparable, so the first job was to build a small honest test set.

## 2. The test clips

Eight clips, recorded or generated for this project:

| Clip | Label | Generator |
|---|---|---|
| real1, real2, real3 | genuine | the project's own recordings |
| fake_11 | generated | ElevenLabs |
| fake2 | generated | ElevenLabs |
| fake3 | generated | not recorded |
| voicemaker | generated | Voicemaker |
| ttsmaker | generated | TTSMaker |

Eight clips is not a benchmark. It is enough to answer one question, which is the question that mattered: does a model separate genuine voices from generated ones at all? A model that cannot get these right will not get a thousand right.

A fourth genuine clip was added later, when AASIST4 was tested, which is why some counts below say 8 and one says 9.

## 3. Approach 1: the RandomForest, as shipped

The RandomForest describes each one-second window with 26 numbers: means of chroma STFT, RMS, spectral centroid, spectral bandwidth, spectral rolloff, zero-crossing rate, and 20 MFCC coefficients. It averages the windows' REAL probabilities across the clip and calls the clip fake when the fake probability reaches 0.5.

What it did on our clips:

| Clip | Fake probability | Verdict | Correct? |
|---|---|---|---|
| fake_11 | 0.704 | FAKE | yes |
| fake2 | 0.921 | FAKE | yes |
| fake3 | 0.894 | FAKE | yes |
| voicemaker | 0.948 | FAKE | yes |
| real1 | 0.865 | FAKE | **no** |
| real2 | 0.706 | FAKE | **no** |
| real3 | 0.818 | FAKE | **no** |

It called everything fake. Four of four generated clips caught, three of three genuine recordings flagged. That is not a detector, it is a constant.

The deeper problem is that no threshold rescues it. The lowest generated score is 0.704 and the lowest genuine score is 0.706: they overlap. A cut at 0.70 catches every generated clip and flags every genuine one. A cut at 0.87 clears the genuine clips but misses fake_11. The best a single threshold can do on these seven clips is 6 of 7, and that number comes from choosing the threshold after looking at the seven clips, so it is not a result.

Why it fails: those 26 features describe the recording, not the generator. Loudness, channel, background noise, microphone, MP3 encoding and speaker all move them. On a small training set, the model learns whatever shortcut separates the two folders it was trained on, and that shortcut does not exist outside those folders. The repository does not document the RandomForest's training data, split or metrics, so we cannot even say what shortcut it learned.

Decision at the time: keep it in the app for comparison, give it no weight in the fused answer, and say plainly on the page that it is not discriminating. It has since been removed from the app entirely (section 10a).

## 4. Approach 2: XLS-R instead of the RandomForest

The next step was to replace hand-built features with a learned speech representation. The XLS-R checkpoint is a wav2vec2-XLS-R-300M backbone with a deepfake head, in the ASVspoof line of work: self-supervised speech features, then a classifier trained on spoofed speech. It looks at the five-second centre segment of the clip, mono, 16 kHz, peak-normalised, and calls the clip fake at 0.5.

| Clip | XLS-R fake probability | Verdict | Correct? |
|---|---|---|---|
| fake_11 | 0.123 | REAL | **no** |
| fake2 | 0.371 | REAL | **no** |
| fake3 | 0.655 | FAKE | yes |
| voicemaker | 0.722 | FAKE | yes |
| ttsmaker | 0.741 | FAKE | yes |
| real1 | 0.165 | REAL | yes |
| real2 | 0.098 | REAL | yes |
| real3 | 0.086 | REAL | yes |

Six of eight: right on every genuine recording, right on three of five generated clips. Both misses are the two ElevenLabs clips.

That pattern is the interesting part. It was not uncertain. fake_11 came back at 0.123, which is a confident "genuine". A model that is uncertain sits near 0.5; a model at 0.12 is telling you the evidence it looks for is not there.

Why: this class of model was trained on ASVspoof-style spoofing, where the giveaway is a vocoder or a concatenative synthesis artefact in the waveform. Modern commercial text-to-speech, ElevenLabs included, generates the waveform with a neural network end to end. The vocoder artefacts the model was trained to hear are not present, so it hears clean speech and says genuine. This is the classic failure of a detector trained on one generation of generators.

## 5. Approach 3: fusing the two models

The idea was reasonable. Two models with different failure modes should cover for each other, and both scores were already being computed.

We pooled the scores in **log-odds**, not by averaging probabilities. Two reasons:

- The two models' numbers are not on the same scale. Averaging 0.123 and 0.704 as probabilities lets whichever model is more extreme drag the answer, regardless of which is more reliable.
- Averaging log-odds is the standard way to combine independent evidence: it is the same as multiplying the odds and renormalising, and it treats a confident score as strong evidence and a middling one as weak evidence.

Weights were XLS-R 3 : RandomForest 1, because XLS-R was clearly the better of the two and RandomForest had no usable operating point.

Result on the same eight clips:

| Clip | XLS-R | RandomForest | Fused | Correct? |
|---|---|---|---|---|
| fake_11 | 0.123 | 0.704 | 0.222 REAL | **no** |
| fake2 | 0.371 | 0.921 | 0.554 FAKE | yes |
| fake3 | 0.655 | 0.894 | 0.734 FAKE | yes |
| voicemaker | 0.722 | 0.948 | 0.809 FAKE | yes |
| ttsmaker | 0.741 | not scored | 0.741 FAKE | yes |
| real1 | 0.165 | 0.865 | 0.320 REAL | yes |
| real2 | 0.098 | 0.706 | 0.191 REAL | yes |
| real3 | 0.086 | 0.818 | 0.198 REAL | yes |

Seven of eight. One better than XLS-R alone, and it fixed exactly one clip: fake2, where RandomForest's 0.921 was strong enough to lift XLS-R's 0.371 over the line.

It did not fix fake_11. XLS-R said 0.123 there, and a 3:1 weighting cannot outvote a model that is confidently wrong. To catch fake_11 the RandomForest would have had to carry more weight than XLS-R, and then it would have flagged the genuine recordings again. That is the whole lesson of fusion:

**Fusion combines opinions. It cannot create information that none of the models has.**

If a model is blind to a generator, its score carries no evidence about that generator. Averaging it with another blind score produces a third blind score with a confident-looking number attached. Weighting only decides which blind model you trust more.

## 6. Why the whole ASVspoof-era family collapses on modern TTS

This is not a quirk of one checkpoint. The published benchmarks say the same thing.

On the Podonos audio deepfake benchmark (4,524 clips, current commercial generators), open-weight systems score:

| System | Training era | Accuracy |
|---|---|---|
| pellav3 | current synthesis | 99.47% |
| NII AntiDeepfake | current synthesis | 70.47% |
| AASIST (2019 LA) | ASVspoof 2019 LA | 48.17% |
| AASIST3 (ASVspoof 5) | ASVspoof 5 | 47.63% |

Nine legacy checkpoints were run, spanning both training generations, and all nine landed between 47.6% and 62.9% on modern commercial TTS. Chance is 50%. Several were degenerate: they called almost everything real, or everything fake.

The AASIST4 model card shows the same gap across 15 public test sets, pooled equal error rate, lower is better:

| System | Pooled EER over 15 sets |
|---|---|
| AASIST4 | 4.05% |
| XLSR-SLS | 16.29% |
| XLSR-TCM | 17.19% |
| Wav2Vec2-AASIST | 18.93% |
| Nes2Net | 22.70% |

And the trap that made everyone think the problem was solved: on ASVspoof 2019 LA, the benchmark those models were built for, they all score under 1% EER. They were not bad models. They were models trained for a world that no longer produces the audio they detect.

The reason, in one sentence: a detector learns the fingerprint of the generators in its training set, and modern voice cloning does not leave that fingerprint.

That is why the failures cluster on ElevenLabs and not on Voicemaker or TTSMaker in our own test. The two misses are the two most realistic generators. The model does better on the outputs that still sound synthetic in the old ways.

## 7. What replaced it: AASIST4

AASIST4 (`lab260/AASIST4`) is a speech anti-spoofing model built specifically to generalise across generators, languages and channels.

What it is:

- **Front-end:** W2V-BERT 2.0, a self-supervised speech model. It turns the waveform into rich speech features rather than hand-measured spectral statistics.
- **Back-end:** a scaled, deeper AASIST graph-attention network with eight branches, which reasons over relationships between spectral and temporal parts of the signal.
- **Training data:** 26,000 hours from 42 corpora in more than 40 languages, including commercial text-to-speech and voice conversion systems. This is the part that matters. The authors' own study of more than 80 trained models found that the front-end matters most, that **training data rather than architecture accounts for the gap to older systems**, and that augmentation is essential.
- **Size:** 581M parameters, 2.33 GB of weights in fp32. Licence CC BY-NC 4.0, non-commercial.
- **Input:** about 4.04 seconds per window (64,600 samples at 16 kHz), pre-emphasis 0.97, shorter clips looped up to that length.

Its published numbers: pooled 4.05% EER across 15 test sets, 0.98% on In-the-Wild, best system on 16 of 20 benchmarks, first on the Speech Anti-Spoofing Arena leaderboard at 2.138%.

On our clips:

| Clip | AASIST4 fake probability | Verdict | Correct? |
|---|---|---|---|
| fake_11 | 0.9989 | FAKE | yes |
| fake2 | 0.8390 | FAKE | yes |
| fake3 | 0.9650 | FAKE | yes |
| voicemaker | 0.9995 | FAKE | yes |
| ttsmaker | 0.9995 | FAKE | yes |
| genuine, four clips | 0.0354, 0.0379, 0.0228, 0.1657 | REAL | yes |

Nine of nine. The gap between the classes is wide: the worst genuine clip sits at 0.166, the weakest generated clip at 0.839. There is no borderline case in the set, which is what a working detector looks like on easy-to-moderate clips.

It is also the slowest model here in wall time to first answer, because it has to load 2.33 GB, but per clip it takes about 0.7 to 1.3 seconds on CPU once loaded.

Honest limits, from the model card itself:

- commercial generators, including OpenAI, Voicemaker and ElevenLabs voices, are still its weakest area: 9 to 14% EER on VoiceWukong English;
- ASVspoof 5 adversarial attacks: 10.8% mean EER;
- unit-selection synthesis (MaryTTS): 16.3%;
- out of scope: partially spoofed audio, singing, environmental sound, replay and physical-access attacks, streaming;
- it sees about 4 seconds at a time, so a long recording is judged on a window unless you ask for all windows.

Nine out of nine on nine clips does not contradict any of that, and nine clips cannot settle it either. The next section is the measurement that counts: the same model, the same threshold, on a public set of 1,866 labelled clips.

## 7a. The first real evaluation

Nine clips can tell you a model is not blind. They cannot tell you how good it is. The first set worth reporting came from `garystafford/deepfake-audio-detection` on Hugging Face (https://huggingface.co/datasets/garystafford/deepfake-audio-detection): 1,866 clips, 933 generated and 933 genuine, English, 16 kHz mono FLAC, 2.5 to 13 seconds each, with the generator written into each filename. The generator names and counts below are the dataset card's own.

The whole set was scored with `tools/aasist4_score.py` on CPU, at the model's own threshold: logit -0.8047, a fake probability of 0.691. It took about 13 minutes.

| Measure | Result |
|---|---|
| Generated clips caught | 927 of 933 (99.4%) |
| Generated clips missed | 6 |
| Genuine clips left alone | 886 of 933 |
| Genuine clips flagged as fake | 47 (5.0% false-positive rate) |
| Accuracy | 97.2% (1,813 of 1,866) |
| Precision | 95.2% |
| Recall | 99.4% |
| Mean fake probability, generated clips | 0.9891 |
| Mean fake probability, genuine clips | 0.2171 |

Per generator, using the dataset card's own names for the filename prefixes:

| Generator | Prefix | Caught |
|---|---|---|
| ElevenLabs voice synthesis | `el_` | 171 of 173 |
| Speechify TTS | `sp_` | 210 of 211 |
| Amazon Polly TTS | `po_` | 207 of 209 |
| Luvvoice TTS | `lv_` | 155 of 156 |
| Hexgrad Kokoro TTS | `hg_` | 68 of 68 |
| Hume AI TTS | `hu_` | 116 of 116 |

Three things to take from this, in order of importance.

First, the false-positive rate is 5%. 47 genuine clips out of 933 were called fake. A model that catches 99.4% of generated speech but flags one real recording in twenty is a screening aid, not a verdict. If the cost of accusing a real person is high, the threshold has to move, and that trade is the user's to make, not the model's.

Second, the misses are not spread evenly. ElevenLabs is the weakest generator at 171 of 173, and it is the same generator that defeated both earlier models outright. AASIST4 does not fail on ElevenLabs the way they did, but it is where its errors live. Amazon Polly, an older and more synthetic-sounding system, still costs two misses, which is a reminder that "modern" is not the only thing that is hard.

Third, the genuine half is YouTube speech, from 14 source recordings, cut into 2.5 to 13 second chunks. That is a real-world-ish condition, but it is not studio audio, not phone audio, and not one laptop microphone. A 5% false-positive rate on YouTube speech does not transfer automatically to a phone call, a voice note, or a noisy room.

What this evaluation does not say: nothing about languages other than English, nothing about clips shorter than 2.5 seconds or longer than 13, nothing about partially spoofed audio, singing, replay or streaming, and nothing about the next generator nobody has released yet.

## 8. Thresholds, and why each model keeps its own

A shared 0.5 everywhere looks tidy and is wrong. The models do not output the same kind of number. This is what each one uses, and what the app uses now that only AASIST4 remains.

| Model | Output | Its own decision point | Used in the app |
|---|---|---|---|
| AASIST4 | logit, higher = more genuine | -0.8046875 logit, the published equal-error-rate threshold | yes, as a fake probability of 0.691 |
| XLS-R | probability | 0.5 | no, removed from this branch |
| RandomForest | probability | 0.5 | no, removed from this branch |
| Fused | probability | 0.5, after each model's own cut is moved to 0.5 | no, removed from this branch |

AASIST4 returns a logit, not a probability. The published threshold is -0.8046875, which as a fake probability is 0.691. Judging AASIST4 at 0.5 would mean a logit of 0, a far more permissive operating point than the one the authors published, and it would make the app disagree with the model card without saying so. So the app uses 0.691 and prints the threshold on the page next to the score.

The fusion has the mirror-image problem. Pooling log-odds only makes sense if every input's decision point sits at the same place, so before pooling, each model's score is shifted so that its own cut lands on 0.5. AASIST4 moves from 0.691 to 0.5, XLS-R and RandomForest are already there. Without that step, AASIST4 would be judged more strictly than the other two inside the fusion, and the fused number would not mean what it claims.

One rule survives the strip, and it is the one that matters: thresholds are not tuned on our clips. Tuning a threshold on nine clips is fitting noise. The published operating point is used as published, the number is printed on the page, and the limitation is stated.

## 9. What combining cannot fix

Worth saying plainly, because it is the question that will be asked:

1. **It cannot give a blind model sight.** Fake_11 stayed wrong through fusion because XLS-R had no evidence about ElevenLabs.
2. **It cannot recover a clip where every model is confidently wrong.** If all inputs are near zero, the pooled answer is near zero.
3. **It does not make the answer calibrated.** A fused probability is a decision aid, not a probability that a clip is fake in any measurable sense.
4. **It does not fix the window.** All models judge a few seconds. A long recording with one spliced sentence is not handled by any of them.
5. **It does not merge the two modes.** Image and audio produce separate verdicts; there is no combined score, and inventing one would combine two unrelated kinds of evidence.
6. **It does not make this a forensic tool.** It returns a model's opinion on one file.

What fusion is genuinely good for here: it keeps the older models visible for comparison, and it produces one number for the page without hiding the individual scores. It is a presentation choice, not a source of accuracy.

## 10. What the current app does

Audio has one path: upload a clip, it is converted to mono 16 kHz, checked for length and silence, and scored by AASIST4 at AASIST4's own threshold. The page shows the verdict, the fake probability, the real score, the threshold it was judged against, and the raw logit.

The three-model version was built and measured first, and then removed from this branch. For the record, here is what it did. It offered four choices:

- **AASIST4** (default): the model that works, at its own threshold.
- **XLS-R**: kept for comparison, and useful for showing the failure mode.
- **RandomForest**: kept for comparison, and useful for showing a model that flags everything.
- **Fused**: AASIST4, XLS-R and RandomForest pooled in log-odds at weights 3 : 1 : 1, each model's own cut moved to 0.5 first.

Fused results on our clips, computed from the measured per-model scores with that rule:

| Clip | Fused fake probability | Verdict |
|---|---|---|
| fake_11 | 0.967 | FAKE |
| fake2 | 0.710 | FAKE |
| fake3 | 0.887 | FAKE |
| voicemaker | 0.992 | FAKE |
| ttsmaker | 0.995 | FAKE |
| genuine, worst case | 0.197 | REAL |

Note what pooling does to fake2: AASIST4 alone gave 0.839, and pooling pulls it down to 0.710 because XLS-R disagreed at 0.371. The verdict is unchanged, the margin is not. With a strong model in the mix, adding weaker models mostly adds noise.

That is the reason the fusion is not in the app. It matched AASIST4 on these clips and never beat it, it needed the two models that failed, and it made the strongest model's answer weaker whenever the weak ones disagreed. A detector that is harder to explain and no more accurate is a liability in a viva, so the app keeps the one model that works and the branch keeps the experiment.

## 10a. What changed on this branch

- Audio is AASIST4 only: the model switch, the XLS-R path, the RandomForest path and the fused path are gone from the page and from the route, not hidden behind a flag.
- `tools/evaluate_audio.py` and `tools/fuse_audio.py` went with them: both need the XLS-R and RandomForest code. `tools/aasist4_score.py` stays and does the scoring, including CSV output for a labelled folder.
- Audio is now converted to mono 16 kHz WAV with ffmpeg before scoring, so every format the page accepts reaches the model in the same shape. The old path handed the original file to the model and only used the decode for the length check.
- The three-model code is on `full-three-model-audio`, not deleted.

## 11. What we would do next

- **Run a second public set**, so 97.2% is not a single number from a single corpus. `mueller91/In-The-Wild` is the natural next one: 8.16 GB, 31,781 clips of real and fake audio of 58 public figures, in the wild, and it is a set where AASIST4 has a published figure of its own (0.98% EER) to compare against.
- **Report equal error rate next to accuracy**, and tune the threshold on labelled data for the domain it will be used in. At 0.691 the model trades 6 missed fakes for 47 flagged real clips; a different cut moves that balance.
- **Score the whole recording** when a clip is longer than the four-second window, instead of judging the first window. `tools/aasist4_score.py --window all` averages windows with 50% overlap; the app does not do that yet.
- **Keep the image and audio verdicts separate.** They are different questions about different evidence.

## 12. Log of attempts

| Attempt | Result | Verdict |
|---|---|---|
| RandomForest as shipped | 4 of 7 correct, flags every genuine clip | not discriminating |
| XLS-R (eliya forensics checkpoint) | 6 of 8 correct, both ElevenLabs clips missed | better, blind to one generator |
| Fuse XLS-R + RandomForest in log-odds | 7 of 8 correct, still misses fake_11 | fusion cannot add information |
| AASIST4, trained across 42 corpora | 9 of 9 correct, wide margins | adopted as the default |
| Fuse AASIST4 + XLS-R + RandomForest | 8 of 8 correct, but dilutes AASIST4's margin | built, measured, then removed from the app |
| Ship AASIST4 alone | 9 of 9, one path, one threshold, one explanation | the version on main |
| AASIST4 on garystafford, 1,866 clips | 927 of 933 generated caught, 47 of 933 genuine flagged, 97.2% accuracy | the reported result, with the false-positive rate stated |
