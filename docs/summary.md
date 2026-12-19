# Project summary: BIM letters A, B and L

## Goal

Collect hand landmark data for three BIM letters, and check whether a simple classifier can tell them apart.

## How it works

1. `collect.py` finds 21 hand points with MediaPipe and saves them as one CSV row per sample.
2. `train.py` compares three classifiers and saves the best one.
3. `predict.py` shows the predicted letter and its confidence live on the webcam.

The data has 208 samples: 69 A, 67 B and 72 L.

## Preprocessing

- **Relative to the wrist:** the hand's position on screen does not matter.
- **Scaled by palm size:** the distance from the camera matters less.
- **Left hands flipped:** all hands face the same way. 35 of the 208 samples were flipped.

## Results

Both columns in each test use the same 208 samples. Only the flip is different.

| Classifier | Time blocks, before | Time blocks, after | Left hands, before | Left hands, after |
|---|---|---|---|---|
| Random forest | 100% | 100% | 35/35 | 35/35 |
| 3-nearest neighbours | 94.7% | 100% | 24/35 | 35/35 |
| SVM | 89.4% | 99.5% | 15/35 | 35/35 |

- **Time blocks:** samples recorded close together stay in the same group, so near-copies are less likely to be in both training and testing.
- **Left hands:** train only on right hands, then test only on left hands.

The flip helped 3-nearest neighbours and SVM. Random forest already had full marks on these two tests. I saved random forest: it tied with 3-nearest neighbours, and its confidence score is more gradual.

I also collected 19 new samples after training an earlier model on 189. It got all 19 right. The saved model has since been retrained on all 208.

## Problems I hit

- **MediaPipe path issue:** MediaPipe could not load its model from a folder path with Arabic letters. The scripts now give MediaPipe the short Windows version of the path, which has no Arabic letters.
- **Left/right hand mismatch:** most samples were right hands, so some models failed on left hands. Flipping the left hands fixed this.
- **Two bad rows:** the first A and B samples showed an open hand. I removed them.

## Limits

- The data comes from one person in a few short sessions. These scores are only on this data and do not show how well the model works for other people.
- The model always answers A, B or L, even for a different sign.

## Next steps

1. Record a separate session and use it only for testing.
2. Add more signers.
3. Add more letters.
