# Emotion Recognition System - TAM Project Cycle - Proj 6

A speech emotion recognition system. You upload a `.wav` voice recording and it predicts the speaker's emotion (for example *happy*, *sad* or *angry*) along with a confidence score.

The project has three parts:

1. **Model training notebook** (Google Colab): extracts acoustic features from the RAVDESS speech dataset and trains a Support Vector Machine (SVM) classifier. It also has an experimental step that transcribes the audio with Whisper and asks a Groq-hosted LLM to judge the emotion from the transcript.
2. **FastAPI backend**: loads the trained SVM and serves predictions over HTTP.
3. **React + Vite frontend**: a web UI where you drop in a `.wav` file, play it back, and see the predicted emotion.

---

## Features

- Upload `.wav` files by drag-and-drop or the file picker, with in-browser playback.
- Emotion prediction from acoustic features using a scikit-learn SVM (`StandardScaler` + RBF-kernel `SVC`).
- Sliding-window inference: long clips are split into overlapping 3.5 s windows, silent windows are skipped, and the class probabilities of the remaining windows are averaged.
- Short clips are zero-padded to a full window.
- Results dashboard with the predicted emotion, a confidence gauge and a plain-language reading of the confidence level.
- REST API with health-check and prediction endpoints.
- Notebook-only: hybrid prediction that combines the SVM result with an LLM's judgement of the Whisper transcript.
- Audio preprocessing scripts for silence trimming, normalization, noise reduction and label generation (RAVDESS + CREMA-D).

## Tech Stack

| Layer | Technologies |
|-------|--------------|
| ML / audio | Python, librosa, NumPy, scikit-learn (SVC, StandardScaler, RandomizedSearchCV), noisereduce, soundfile, pandas, matplotlib |
| Speech-to-text and LLM (notebook only) | OpenAI Whisper (`base` model, run locally), Groq API (`llama-3.3-70b-versatile`) |
| Backend | FastAPI, Uvicorn, python-multipart |
| Frontend | React 19, Vite 8, Tailwind CSS 4, oxlint |
| Training environment | Google Colab + Google Drive |

## Project Structure

```
Emotion-Recognition-System/
├── Emotion_Recog_Model_Groq_Whisper.ipynb  # Colab notebook: feature extraction, SVM training, Whisper + Groq step
├── emotion_recog_model_groq_whisper.py     # Python export of the notebook (contains Colab-only code such as `!pip`)
├── emotion_svm_model.pkl                   # Trained sklearn Pipeline (StandardScaler + SVC), loaded by the backend
├── label_encoder.pkl                       # sklearn LabelEncoder that maps class indices to emotion names
├── happy.wav                               # Sample audio clip used by test.py
├── test.py                                 # Stand-alone script that runs the SVM on happy.wav (no server needed)
├── requirements.txt                        # Python deps for the notebook and preprocessing scripts
├── data/
│   └── csv/labels.csv                      # filepath,emotion labels produced by scripts/generate_labels.py
├── scripts/                                # Audio preprocessing utilities
│   ├── trim_silence.py                     # Demo: trim leading/trailing silence on one file and plot it
│   ├── normalize_audio.py                  # Demo: peak-normalize one file and plot it
│   ├── noise_reduction.py                  # Demo: spectral noise reduction on one file and plot it
│   ├── clean_dataset.py                    # Batch clean RAVDESS (trim + normalize + denoise, 16 kHz)
│   ├── clean_crema.py                      # Batch clean CREMA-D (trim top_db=20 + normalize + denoise)
│   └── generate_labels.py                  # Build data/csv/labels.csv from the cleaned datasets
├── backend/
│   ├── main.py                             # FastAPI app (/health, /predict)
│   ├── predictor.py                        # Loads the .pkl files, extracts features, runs sliding-window inference
│   └── requirements.txt                    # Backend Python deps
└── frontend/
    ├── index.html
    ├── package.json
    ├── vite.config.js
    └── src/
        ├── App.jsx
        ├── services/api.js                 # Calls the backend at http://localhost:8000
        └── components/                     # HeroSection, FileUploader, AudioPlayer, AnalyzeButton, ResultsDashboard
```

## Datasets

- **RAVDESS** (Ryerson Audio-Visual Database of Emotional Speech and Song): actor folders `Actor_01` to `Actor_24`. The emotion is read from the third field of each file name (`03-01-<emotion>-...wav`):
  `01` neutral, `02` calm, `03` happy, `04` sad, `05` angry, `06` fearful, `07` disgust, `08` surprised.
- **CREMA-D**: the emotion is read from the third `_`-separated field of the file name: `ANG`, `DIS`, `FEA`, `HAP`, `NEU`, `SAD`.

Raw and cleaned audio is **not** in the repository (see `.gitignore`). To run the scripts, download the datasets yourself and place them at:

```
data/raw-dataset/Actor_XX/*.wav   # RAVDESS
data/crema-d/*.wav                # CREMA-D
```

**Which data trained the shipped model?** The notebook trains on raw RAVDESS speech only (`audio_speech_actors_01-24` on Google Drive), using all 8 RAVDESS emotions including *calm*. It does **not** read `data/csv/labels.csv` or the cleaned audio. `labels.csv` (8,690 rows: RAVDESS without *calm*, plus CREMA-D) is produced by the preprocessing pipeline below but is not used by the current training code. The shipped `label_encoder.pkl` holds the 8 classes `angry, calm, disgust, fearful, happy, neutral, sad, surprised`.

## Preprocessing Pipeline (`scripts/`)

Run the scripts from the repository root, since they use paths relative to it.

1. **`clean_dataset.py`** (RAVDESS): loads each file at 16 kHz, trims silence (`librosa.effects.trim`), peak-normalizes (`librosa.util.normalize`), reduces noise (`noisereduce.reduce_noise`), and writes the result to `data/cleaned-dataset/Actor_XX/`.
2. **`clean_crema.py`** (CREMA-D): same steps at the native sample rate with `top_db=20`, writing to `data/cleaned-crema-d/`.
3. **`generate_labels.py`**: walks both cleaned folders, maps file-name codes to emotion labels, and writes `data/csv/labels.csv` (`filepath,emotion`). It also prints how many clips each class has.

`trim_silence.py`, `normalize_audio.py` and `noise_reduction.py` are single-file demos. Each one processes `data/raw-dataset/Actor_01/03-01-01-01-01-01-01.wav` and plots the waveform before and after.

> Note: the committed `labels.csv` contains Windows-style paths (`./data/cleaned-dataset\Actor_01\...`). Run `generate_labels.py` again to get paths that work on your OS.

## How the Model Works

### Feature extraction
Each audio window (sample rate 22,050 Hz) is turned into a **214-dimensional** feature vector with librosa. The vector holds the **mean and standard deviation over time** of:

| Feature | Dimensions |
|---------|-----------|
| MFCC | 40 |
| Chroma (STFT) | 12 |
| Mel spectrogram (dB) | 40 |
| Spectral contrast | 7 |
| Tonnetz (computed on the harmonic component) | 6 |
| Zero-crossing rate | 1 |
| RMS energy | 1 |

That is 107 values, times 2 (mean + std) = 214.

### Training (notebook)
- Each RAVDESS clip is loaded for 3.5 s starting at a 0.4 s offset.
- **Data augmentation**: each clip contributes three samples: the original, one with Gaussian noise added (factor 0.005), and one pitch-shifted by a random amount in [-2, +2] semitones.
- Labels are encoded with `LabelEncoder`, and the data is split 80/20 into train and test sets (stratified, `random_state=42`).
- Model: `Pipeline([StandardScaler(), SVC(probability=True, class_weight="balanced")])`, tuned with `RandomizedSearchCV` (3-fold CV) over `C ∈ {1, 5, 10, 20, 50}`, `gamma ∈ {scale, auto, 0.001, 0.01}`, RBF kernel.
- The best pipeline is pickled to `emotion_svm_model.pkl` and the encoder to `label_encoder.pkl`.
- The run saved in the notebook output picked `C=20, gamma=0.01`, with a best CV accuracy of about 0.706 and a held-out test accuracy of 0.787 on 864 samples. These numbers come from the notebook's saved output and are not an independent benchmark. The test split contains augmented copies of the same recordings as the training split.

### Inference (backend, `test.py`, notebook)
1. Load the audio at 22,050 Hz and zero-pad it if it is shorter than 3.5 s.
2. Slide a 3.5 s window with 50% overlap across the clip.
3. Skip windows whose RMS is below 0.01 (silence).
4. Run `predict_proba` on each remaining window and **average the probability vectors**.
5. The class with the highest mean probability is the prediction, and its mean probability is the confidence. If every window is silent, the backend returns `NEUTRAL` with confidence `0.0`.

### What Whisper and Groq are used for (notebook only)
The notebook adds an experimental text-based second opinion. **The backend and frontend do not use it. They rely on the SVM alone.**

1. **Whisper** (`base` model, run locally) transcribes the uploaded audio.
2. The transcript goes to the **Groq API** (`llama-3.3-70b-versatile`, temperature 0, JSON response) with a prompt that asks for one of the 8 emotions plus a confidence.
3. `weighted_prediction` combines the two results:
   - If the SVM confidence is ≥ 0.80, the SVM result is used.
   - If the LLM call failed or returned confidence 0, the SVM result is used.
   - If both agree, the combined confidence is `0.65 × acoustic + 0.35 × LLM`.
   - If they disagree, the label with the higher weighted score (`0.65 × acoustic` vs `0.35 × LLM`) wins.

## Setup and Installation

### Prerequisites
- Python 3.10+ (the backend uses `str | None` type syntax)
- Node.js and npm (Vite 8 needs a recent Node release, 20.19+ or 22.12+)
- ffmpeg, only if you run Whisper in the notebook

### Backend
```bash
git clone https://github.com/TAM-VIT/Emotion-Recognition-System.git
cd Emotion-Recognition-System

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r backend/requirements.txt
```

The model files were pickled with **scikit-learn 1.6.1**. If you get unpickling errors or version warnings, pin that version: `pip install scikit-learn==1.6.1`.

### Frontend
```bash
cd frontend
npm install
```

### Notebook / preprocessing dependencies (optional)
The root `requirements.txt` lists the packages for the notebook and the `scripts/` folder (pandas, noisereduce, matplotlib, tqdm, kagglehub, openai-whisper, groq, ...).

> Note: the root `requirements.txt` currently ends with two plain-text lines ("running backend: ..." / "running frontend: ..."), so `pip install -r requirements.txt` will fail. Delete those two lines first, or install the listed packages by hand.

## Environment Variables

The backend and frontend need **no** environment variables or API keys.

The notebook's Whisper + Groq step needs a Groq API key. The notebook reads it from **Google Colab Secrets** with the secret name:

- `GroqAPI`, read via `google.colab.userdata.get("GroqAPI")`

If you run the code outside Colab, pass your own key in (for example through a `GROQ_API_KEY` environment variable) and **never commit it**. `.env` files are already git-ignored.

## How to Run

### 1. Start the backend
Run it from inside `backend/`, because `main.py` imports `predictor` as a top-level module. `predictor.py` finds the `.pkl` files in the repository root on its own.

```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The models load at startup. Interactive API docs are at http://localhost:8000/docs.

### 2. Start the frontend
```bash
cd frontend
npm run dev
```

Open the URL Vite prints (by default http://localhost:5173). The frontend sends requests to `http://localhost:8000`, which is hard-coded in `frontend/src/services/api.js`.

Other frontend scripts: `npm run build`, `npm run preview`, `npm run lint`.

### 3. Quick test without the server
From the repository root:
```bash
python test.py
```
This runs the same sliding-window SVM prediction on `happy.wav` and prints the predicted emotion and confidence.

### 4. Retraining (optional)
Open `Emotion_Recog_Model_Groq_Whisper.ipynb` in Google Colab. Put the RAVDESS speech folder at `MyDrive/audio_speech_actors_01-24` and, for the Whisper/Groq step, add a `GroqAPI` secret. Then run all cells. The new `emotion_svm_model.pkl` and `label_encoder.pkl` are written to `MyDrive/Emotion_Recognition_Model/`. Copy them into the repository root to use them in the backend.

## API Endpoints

Base URL: `http://localhost:8000`

### `GET /health`
Liveness check.
```json
{ "status": "ok", "model_loaded": true }
```

### `POST /predict`
Takes `multipart/form-data` with a single field `file` (a `.wav` file).

```bash
curl -X POST http://localhost:8000/predict -F "file=@happy.wav"
```

Success (`200`):
```json
{ "success": true, "prediction": "HAPPY", "confidence": 0.8452 }
```
`prediction` is the upper-cased label: one of `ANGRY, CALM, DISGUST, FEARFUL, HAPPY, NEUTRAL, SAD, SURPRISED`. `confidence` is the mean window probability (0 to 1), rounded to 4 decimal places.

Errors:
- `400`: the file name does not end in `.wav`, or the file is empty.
- `500`: audio processing failed. The response includes an `error` message and `detail`.

The error body has the shape `{ "detail": { "success": false, "error": "...", ... } }`.

CORS is open to all origins (`allow_origins=["*"]`). Restrict it before deploying.

## Contributors

This repository builds on the original project at **[Genix2096/Emotion-Recognition-System](https://github.com/Genix2096/Emotion-Recognition-System)**.

Contributors, from the git history:

- **Muralidharan** ([@Genix2096](https://github.com/Genix2096)): project setup, preprocessing scripts, FastAPI backend, React frontend
- **arun-srn** ([@arun-srn](https://github.com/arun-srn)): model training notebooks (SVM + Whisper/Groq) and trained model files

Developed as part of the **TAM Project Cycle (Project 6)**.
