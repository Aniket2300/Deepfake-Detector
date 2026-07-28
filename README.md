# DeepFake Detector

A binary image classifier that predicts whether a face photo is real or AI-generated (fake), built with transfer learning on ResNet18 and explained with Grad-CAM.

## Overview

- **Task:** Real vs. fake face classification
- **Dataset:** [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) (Kaggle) — 100k train / 20k valid / 20k test, balanced classes
- **Model:** ResNet18 (ImageNet-pretrained), fine-tuned on `layer4` + a custom classification head
- **Explainability:** Grad-CAM heatmaps showing which pixels drove each prediction

## Results

| Metric | Score |
|---|---|
| Test accuracy | 99% |
| ROC-AUC | 0.999 |
| Precision (fake / real) | 0.98 / 0.99 |
| Recall (fake / real) | 0.99 / 0.98 |

## Architecture

- Backbone: `torchvision.models.resnet18`, ImageNet weights
- Fine-tuned layers: `layer4` (low LR, 1e-4) + a new head (higher LR, 1e-3):
  ```
  Linear(512 → 128) → ReLU → Dropout(0.3) → Linear(128 → 2)
  ```
- Loss: Cross-entropy with label smoothing (0.1) — keeps predicted probabilities calibrated instead of saturating at 0%/100% confidence
- Optimizer: Adam, differential learning rates per layer group

## Pipeline

1. **`preprocess_faces.py`** — one-time step. Detects the face in each source image (OpenCV Haar cascade) and crops to it with a margin, saving a new dataset copy. Falls back to the full original image if no face is detected (~3% of this dataset).
2. **`train.py`** — trains the model on the cropped dataset. Training-set images get `RandomResizedCrop` + horizontal flip augmentation; validation/test stay on a fixed resize for stable, comparable metrics. Saves the trained weights and prints a full evaluation report (classification report, confusion matrix, ROC-AUC) on the held-out test set.
3. **`gradcam.py`** — loads the trained model and generates original/heatmap-overlay image pairs for a sample of test images, so predictions can be visually sanity-checked rather than trusted blindly.

## Usage

```bash
pip install torch torchvision scikit-learn tqdm opencv-python==4.13.0.92 matplotlib

python preprocess_faces.py   # one-time: crop faces into data/real_vs_fake_cropped/
python train.py              # train + evaluate, saves models/deepfake_resnet18.pt
python gradcam.py            # generates heatmaps in gradcam_outputs/
```

Run `gradcam.py` on a specific image instead of random test samples with:
```bash
python gradcam.py path/to/image.jpg
```

## Known limitation

Grad-CAM analysis surfaced a real shortcut-learning problem worth documenting rather than hiding. Early versions of the model, trained on uncropped images, sometimes based "fake" predictions on background or clothing (a hat, a headscarf) rather than the face. Cropping to the detected face region fixed most of these cases, and adding random-crop augmentation during training further reduced a secondary shortcut where the model leaned on a fixed border artifact from the crop itself.

However, some cases remain: when a face is partly occluded (glasses, ski goggles) or set against a strongly textured background, the model can still pull attention away from actual facial features. This wasn't resolved — the natural next step would be face-segmentation masking (zeroing out all non-face pixels, not just cropping near the face) to remove that possibility entirely. Left as a direction for future work rather than pursued here.

This means the reported 99% accuracy / 0.999 ROC-AUC likely reflects strong performance specifically on this dataset's generation method and photo style, and may not generalize as well to deepfakes from different generators or to photos with heavy occlusion — a caveat worth keeping in mind before treating this as a general-purpose detector.

## Project structure

```
DeepFake_Detector/
├── data/
│   ├── real_vs_fake/real-vs-fake/{train,valid,test}/{real,fake}/   # original dataset
│   └── real_vs_fake_cropped/real-vs-fake/{train,valid,test}/{real,fake}/  # face-cropped copy
├── models/
│   └── deepfake_resnet18.pt
├── gradcam_outputs/
├── preprocess_faces.py
├── train.py
├── gradcam.py
└── evaluate.py
```