# Signa - Sign Language Recognition Platform

<p align="center">
  <img src="static/signa-logo.png" alt="Signa logo" width="160">
</p>

A real-time platform that turns hand signs into live speech and text, built to help deaf users communicate and create online content: live streams, online meetings, and recorded videos with subtitles and generated voice.

Graduation project, Faculty of Engineering, Mansoura University.

## Features

- **Live Dashboard** - recognizes signs from the webcam in real time and speaks them out loud, designed to run in the background during a live stream or call.
- **Alphabet Mode** - A-Z letter-by-letter spelling (plus SPACE) for names, places, and words outside the gesture vocabulary.
- **Creator Mode** - records video while recognized signs become embedded subtitles with generated voice-over, producing a ready-to-share video.

## Demo videos

- [Live Dashboard Demo 1](https://youtu.be/zm9AV_j7lrE)
- [Live Dashboard Demo 2](https://youtu.be/9SNOff9OXmc)
- [Creator Mode Demo](https://youtu.be/Mo9tAoXZSi8)

## How it works

1. The browser captures webcam frames (MediaDevices API) and sends them to the backend.
2. MediaPipe extracts 63 hand-landmark features per frame.
3. Features are normalized with a StandardScaler and classified by a neural network.
4. Confidence thresholds and smoothing buffers keep the real-time output stable.
5. Results come back as text, speech (Web Speech API / generated TTS), or subtitled video.

## AI Models

### Word Gesture Model
- Input: 63 MediaPipe hand-landmark features, StandardScaler normalization
- Architecture: feed-forward neural network (MLP)
  - Dense(160, ReLU) -> BatchNorm -> Dropout(0.35)
  - Dense(96, ReLU) -> BatchNorm -> Dropout(0.3)
  - Dense(64, ReLU) -> BatchNorm -> Dropout(0.25)
  - Dense(32, ReLU) -> BatchNorm -> Dropout(0.15)
  - Softmax output over 17 word gestures
- Training: 400 samples/class, Adam (lr 0.001), sparse categorical cross-entropy
- Decision logic: confidence threshold 0.8, smoothing buffer of 7 predictions
- **Test accuracy: 99.35%**
- Vocabulary: HELLO, GOODBYE, THANK YOU, PLEASE, SORRY, GOOD, BAD, LOVE, PAIN, HELP, WATER, FOOD, SLEEP, BATHROOM, I, NEED, WAIT

### Alphabet Model
- Same pipeline as the gesture model, trained with 1000 samples/class
- A-Z letters; buffer logic with 0.85 s cooldown, confidence threshold 0.9, clear-buffer option
- **Test accuracy: 99.30%**


## Setup

```bash
pip install -r requirements.txt
```

The trained model artifacts are not in this repository (they are large binaries). To generate them: collect samples with `collect_data_v2.py` (gestures) and `collect_alphabet_data.py` (alphabet), then train with `train_model_v2.py` and `train_alphabet_model.py`. The app expects the resulting files under `static/model/`: `gesture_model.keras`, `alphabet_model.keras`, `scaler_v2.pkl`, `label_map_v2.json`, `alphabet_scaler.pkl`, `alphabet_label_map.json`.

Set the initial password with the `SIGNA_PASSWORD` environment variable, then:

```bash
python app.py
```

See `USAGE.md` for the full original documentation.

## Backend (Flask)

Middle layer between the UI and the AI models: loads the models, scalers, and label maps, applies confidence/smoothing logic, generates text-to-speech audio, and saves creator videos and metadata.

| Endpoint | Purpose |
| --- | --- |
| `/api/detect` | Gesture and alphabet recognition |
| `/api/creator/tts` | Generate TTS audio |
| `/api/clear-alphabet-buffer` | Reset current spelling |
| `/api/toggle-alphabet-mode` | Switch between modes |
| `/api/creator/save-video` | Save recorded creator video |

Runtime files: `gesture_model.keras`, `alphabet_model.keras`, scaler files, label maps, `creator_videos.json`.

## Frontend

Plain HTML5, CSS3, and JavaScript:
- MediaDevices API for webcam access
- Canvas API for video frames and subtitle overlay
- MediaRecorder API for creator-mode recording
- Web Speech API for live speech output

Pages: Live Dashboard (camera, current sign, history, audio controls), Alphabet UI (toggle, letter buffer, clear), Creator page (record, live transcript, preview, gallery with download/delete), plus a shared sidebar (language selector, camera selector, account settings).

## Challenges solved

- Similar-looking gestures and confusable letters (A/S/T/M/N, U/V/R)
- Lighting and camera-quality variation in real-world conditions
- Real-time stability: avoiding repeated letters and words through thresholds, buffers, and cooldowns
- Syncing generated speech with recorded video

## Future work

- Expand the gesture vocabulary with more words and phrases
- Larger, more diverse sign-language dataset
- More sign languages and dialects
- Mobile app
- Direct publishing to social media platforms
