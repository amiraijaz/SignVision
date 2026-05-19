# SignVision Dataset

MediaPipe Holistic keypoint sequences for 8 Urdu sign-language phrases.

## Structure

```
MP_Data/
├── Good morning/
│   ├── 0/              # sequence index (0..39)
│   │   ├── 0.npy       # frame 0 keypoints (1662-dim float32)
│   │   ├── 1.npy
│   │   └── ...39.npy   # 40 frames per sequence
│   ├── 1/
│   └── ...39/          # 40 sequences per class
├── How are you/
├── I am fine/
├── Thank you/
├── What is your name/
├── Nice to meet you/
├── Can you help me/
└── Listen to me/
```

**Totals:** 8 classes × 40 sequences × 40 frames = **12,800 keypoint files**.

## Keypoint format

Each `.npy` stores a flat 1662-dim vector from MediaPipe Holistic:

| Component  | Landmarks | Dims/landmark | Total |
|------------|-----------|---------------|-------|
| Pose       | 33        | 4 (x, y, z, visibility) | 132 |
| Face       | 468       | 3 (x, y, z)   | 1404 |
| Left hand  | 21        | 3             | 63   |
| Right hand | 21        | 3             | 63   |
| **Sum**    |           |               | **1662** |

If a body part is not detected, that block is zero-filled (see
`extract_keypoints` in [../src/realtime_inference.py](../src/realtime_inference.py)).

## Collection

Captured live via webcam by team members using the data-collection cells in
[../notebooks/dataExtract_and_model_training.ipynb](../notebooks/dataExtract_and_model_training.ipynb).
Multiple takes, varied lighting and backgrounds.

## Loading

```python
import numpy as np, os
seq = np.array([np.load(f"dataset/MP_Data/Good morning/0/{f}.npy") for f in range(40)])
# seq.shape == (40, 1662)
```
