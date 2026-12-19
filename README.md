# BIM Sign Recognizer

This project collects hand landmark data for three letters of BIM (Bahasa Isyarat Malaysia, Malaysian Sign Language): **A**, **B** and **L**. It uses a webcam and MediaPipe 0.10.21 to find 21 points on one hand. It can also train a classifier on that data and recognise the letters live.

For the results and what I learned, see [docs/summary.md](docs/summary.md).

**Demo video:** [Watch on Google Drive](https://drive.google.com/file/d/1Mr6xDurCLKN6ANcJ7MY9fI1SW0oTpjF_/view?usp=sharing)

## Install

You need a Windows PC with a webcam. Run all commands in PowerShell.

1. Install **Python 3.11**. Newer versions such as 3.13 do not work with MediaPipe 0.10.21.

   ```powershell
   winget install Python.Python.3.11
   ```

2. Install the Microsoft Visual C++ runtime, which MediaPipe needs. Skip this if you already have it.

   ```powershell
   winget install Microsoft.VCRedist.2015+.x64
   ```

3. Close PowerShell and open it again. Then download this project and go into its folder. This needs [Git](https://git-scm.com/download/win). Without Git, use **Code > Download ZIP** on GitHub, extract it, and open PowerShell in that folder.

   ```powershell
   git clone https://github.com/osi27I/aqwise-bim-sign-recognizer.git
   cd aqwise-bim-sign-recognizer
   ```

4. Create a virtual environment (venv):

   ```powershell
   py -3.11 -m venv .venv
   ```

5. Install the packages. This can take several minutes.

   ```powershell
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

## Quick start

A trained model is included, so you can try live recognition straight away:

```powershell
.venv\Scripts\python.exe src\bim_collector\predict.py
```

## Run

Run these from the project folder.

### 1. Collect samples

```powershell
.venv\Scripts\python.exe src\bim_collector\collect.py
```

Click the webcam window first so that it receives your key presses.

| Key | Action |
|---|---|
| A, B or L | Save the current hand as a sample of that letter |
| Q | Quit |

The screen shows how many samples each letter has. New samples are added to the existing files.

### 2. Train

```powershell
.venv\Scripts\python.exe src\bim_collector\train.py
```

This compares three classifiers, prints their accuracy, and saves the best one to `models/bim_model.joblib`. Run it again after you collect more data.

### 3. Predict live

```powershell
.venv\Scripts\python.exe src\bim_collector\predict.py
```

This shows the predicted letter and its confidence on the webcam image. Press Q to quit. It always picks A, B or L, even if you show a different sign.

## Data format

Each letter has its own folder in `data/raw`:

```text
data/raw/
  A/samples.csv
  B/samples.csv
  L/samples.csv
```

- The first line of each file is a header: `x0, y0, z0, x1, y1, z1, ... x20, y20, z20`.
- Every other line is **one sample**.
- A sample has 21 landmarks × 3 values (x, y, z) = **63 numbers**.
- `x` and `y` are positions in the image, normally from 0 to 1. `x` goes left to right and `y` goes top to bottom.
- `z` is depth compared with the wrist. A smaller value is closer to the camera.
- Landmark 0 is the wrist.

The webcam image is mirrored before the landmarks are found, so the saved data is mirrored too.

### Samples per letter

| Letter | Samples |
|---|---|
| A | 69 |
| B | 67 |
| L | 72 |
| **Total** | **208** |

## Troubleshooting

| Message | What to do |
|---|---|
| `No suitable Python runtime found` | Install Python 3.11, then open a new PowerShell window |
| `No module named 'mediapipe'` | Use `.venv\Scripts\python.exe`, not plain `python` |
| `DLL load failed` | Install the Visual C++ runtime (step 2) |
| `Could not open the webcam` or `Could not read a frame` | Close other apps that use the camera, and check that the Windows Camera app shows a picture |
| `MediaPipe can't load from this folder` | Move the project to a path with only English letters |

## Project files

| File | Purpose |
|---|---|
| `src/bim_collector/collect.py` | Collects samples from the webcam |
| `src/bim_collector/mediapipe_path.py` | Lets MediaPipe load from a path with Arabic letters |
| `src/bim_collector/preprocess.py` | Prepares landmarks for training and prediction |
| `src/bim_collector/train.py` | Compares classifiers and saves the best one |
| `src/bim_collector/predict.py` | Recognises letters live |
| `models/bim_model.joblib` | The trained model |
| `requirements.txt` | Python packages to install |
