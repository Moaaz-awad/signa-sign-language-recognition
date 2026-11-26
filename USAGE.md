# Signa

Signa is a Flask web app for sign language recognition and creator-style video generation.
It is designed to help deaf people create content and share their ideas with the world through both live streaming and pre-recorded videos.

The platform combines live webcam detection, multilingual speech output, camera switching, account settings, Creator Mode recording, and Alphabet Mode spelling. Through the main dashboard, users can start real-time sign detection while using other tabs or applications at the same time, allowing them to go live or create content while the recognition system runs in the background.

In addition to live content creation, Creator Mode enables users to record videos that are automatically processed with burned subtitles and generated voice output for every detected sign or spelled word. The final video becomes ready to upload directly to any social media platform.

The main goal of Signa is to empower deaf creators and help them become active content creators online. Many deaf people have valuable ideas, experiences, and knowledge that can benefit society, and this platform gives them an easier way to communicate with a wider audience. At the same time, it can also help them benefit financially, since content creation has become an important source of income for many people today.

This README is the single combined guide for the project. It replaces the old separate technology stack document, Alphabet Mode guide, and Alphabet Mode quick start guide.

## What The App Does

The browser captures frames from the selected camera, sends them to the backend, and the backend:

1. Extracts hand landmarks using MediaPipe.
2. Normalizes the landmark features with the saved scaler.
3. Predicts the gesture or alphabet letter with a trained TensorFlow/Keras model.
4. Returns the sign, confidence, current mode state, and system states back to the UI.

The app includes two recognition modes:

- **Gesture Mode**: recognizes predefined signs such as `HELLO`, `THANK_YOU`, `HELP`, `WATER`, and others.
- **Alphabet Mode**: recognizes ASL alphabet letters A-Z plus `SPACE`, allowing users to spell full words letter by letter.

The app also includes Creator Mode, which records a video from the browser camera, overlays live subtitles, and merges generated TTS audio into the final recording.

## Latest Features

- Camera selector on the dashboard for choosing between available video input devices.
- Persistent camera preference stored in the browser so the same camera is reused later.
- Live detection controls with start, stop, clear history, and speak-last-sign actions.
- Auto speech toggle and manual speech playback for the last detected sign.
- Site language feature with a globe button and modal for translating the dashboard and creator UI.
- Site language is separate from voice language selection, which controls speech output and TTS only.
- Standardized selector styling across the dashboard and creator pages.
- Creator Mode recording with canvas-based video capture, burned subtitles, and generated TTS audio.
- Preview, save, download, and delete workflow for creator videos.
- Multilingual output support for English, Arabic, French, and Spanish.
- Account settings for updating display name and password.
- Alphabet Mode for spelling words letter by letter using ASL letters A-Z and `SPACE`.
- Independent alphabet pipeline with its own dataset, training script, model, scaler, and label map.
- Alphabet Mode support in both Dashboard Live Detection and Creator Mode.

## Main Pages

- `/login`: user login page.
- `/dashboard`: real-time sign detection, alphabet spelling, camera selection, detection history, and audio controls.
- `/account`: update the display name and password.
- `/creator`: Creator Mode for recording, subtitle rendering, TTS generation, alphabet spelling, and video management.

<!-- `/welcome` transition page removed from the app. -->

## Technology Stack

### Languages And Formats

| Language | Used For |
|---|---|
| Python | Backend, model loading, data collection, training, and API logic |
| HTML | Page structure |
| CSS | Styling and responsive layout |
| JavaScript | Camera capture, UI updates, detection flow, and speech control |
| JSON | Account settings, labels, alphabet mappings, and creator metadata |
| NumPy `.npy` | Stored hand landmark samples for model training |

### Frontend And Browser APIs

| Technology | Used For |
|---|---|
| MediaRecorder API | Recording Creator Mode video in the browser |
| Canvas API | Drawing the live frame and burned subtitles |
| Web Audio API | Mixing generated TTS audio into the recording stream |
| Fetch API | Calling backend endpoints from dashboard and creator pages |
| Media Devices API | Enumerating and switching cameras |
| Web Speech API | Browser speech output in live detection |
| Font Awesome | UI icons |

### Python Libraries

| Library | Used For |
|---|---|
| Flask | Web server and route handling |
| Werkzeug | Flask internals and request/response support |
| TensorFlow / Keras | Gesture and alphabet model training and prediction |
| MediaPipe | Hand landmark detection |
| OpenCV | Image and frame handling |
| NumPy | Feature arrays and numerical processing |
| pandas | Data handling during training and analysis |
| matplotlib | Plotting and training visualization |
| seaborn | Statistical visualization |
| Pillow | Image reading support |
| scikit-learn | Feature scaling, splitting, preprocessing, and metrics |
| gTTS | Server-side text-to-speech generation for Creator Mode |
| moviepy | Video processing utility for extension and future workflows |
| pydub | Audio processing utility for extension and future workflows |

## How The Recognition Flow Works

### Dashboard Flow

1. The user opens the dashboard and can choose a camera from the camera selector.
2. The browser captures a frame from the selected webcam.
3. The frame is sent to `POST /api/detect`.
4. Python extracts 63 landmark values from the detected hand.
5. If no hand is visible, the backend returns `NO HAND`.
6. The active model predicts either a gesture or an alphabet letter.
7. Low-confidence predictions are returned as `LOW CONFIDENCE`.
8. A smoothing buffer stabilizes the output before it is shown in the UI.
9. Repeated gestures are suppressed with `WAITING` until a new actionable sign appears.

System gestures are excluded from history and spoken output:

- `NO HAND`
- `NO SIGN`
- `WAITING`
- `LOW CONFIDENCE`

### Gesture Mode Flow

1. The user starts live detection.
2. The backend uses the main gesture model files:
   - `gesture_model.keras`
   - `scaler_v2.pkl`
   - `label_map_v2.json`
3. The detected sign is displayed in the dashboard.
4. If auto speech is enabled, the translated sign is spoken aloud.
5. Actionable signs are saved into the live history.

### Alphabet Mode Flow

Alphabet Mode allows the user to spell words letter by letter using ASL alphabet signs.

1. The user clicks **Alphabet Mode: OFF** to enable the mode.
2. The same `/api/detect` endpoint switches internally from gesture detection to alphabet detection.
3. The backend extracts 63 MediaPipe hand landmark features from the frame.
4. The alphabet scaler normalizes the features.
5. The alphabet model predicts one of the alphabet classes: `A-Z` or `SPACE`.
6. Predictions are smoothed over multiple frames to reduce false positives.
7. Letters are added to an alphabet buffer.
8. When `SPACE` is detected, the current buffer is joined into a complete word.
9. The completed word is spoken aloud and added to the transcript.
10. The buffer is cleared so the user can start spelling the next word.

Example:

```text
G + O + SPACE  ->  GO
H + E + L + L + O + SPACE  ->  HELLO
```

Alphabet Mode is separate from Gesture Mode. It has its own model, scaler, label map, dataset, and training script, so it does not break or change the main word/gesture recognition model.

### Creator Mode Flow

1. The user opens `/creator` and grants camera access.
2. The app captures the camera stream and renders it to a hidden canvas.
3. Live detection runs while recording.
4. In Gesture Mode, actionable signs are translated and added to the transcript.
5. In Alphabet Mode, completed words are added to the transcript after the `SPACE` sign.
6. The subtitle text is burned into the canvas output during recording.
7. The app requests TTS audio from `POST /api/creator/tts`.
8. The canvas video track and the generated audio track are combined into one recording stream.
9. The final WebM video can be previewed, saved, downloaded, or deleted.

## Alphabet Mode

### Overview

Alphabet Mode is a feature that lets users spell words using American Sign Language alphabet signs. Instead of being limited to a fixed list of predefined words, users can form custom words by signing each letter.

### Alphabet Mode Features

- **Letter-by-letter recognition**: supports A-Z plus `SPACE`.
- **Word formation**: automatically buffers letters into words.
- **Auto speech**: pronounces completed words when `SPACE` is detected.
- **Mode toggle**: switch between Gesture Mode and Alphabet Mode without reloading the page.
- **Dashboard support**: works in the Live Recognition page.
- **Creator Mode support**: completed words can be added to video subtitles and TTS output.
- **Separate pipeline**: uses a separate alphabet model so the original gesture model remains unchanged.
- **Buffer clearing**: users can clear the current spelling buffer manually.

### Supported Alphabet Classes

Alphabet Mode supports:

- `A` through `Z`
- `SPACE`

The `SPACE` class is used as a word-completion signal. When the user signs `SPACE`, the current letter buffer is joined into a word, spoken aloud, added to the transcript, and then cleared.

### Alphabet Pipeline Structure

```text
Alphabet Pipeline
├── collect_alphabet_data.py       # Alphabet data collection script
├── train_alphabet_model.py        # Alphabet model training script
├── dataset/alphabet/              # Alphabet dataset directory
│   ├── A/
│   ├── B/
│   ├── C/
│   └── ... through Z and SPACE
├── static/alphabet_mode.js        # Alphabet mode frontend logic
├── static/model/                  # Saved alphabet runtime artifacts
│   ├── alphabet_model.keras
│   ├── alphabet_scaler.pkl
│   └── alphabet_label_map.json
└── app.py                         # detect_alphabet() and alphabet APIs
```

### Alphabet Data Collection

Run:

```bash
python collect_alphabet_data.py
```

For each letter:

1. Press `s` to activate capture mode.
2. Show the correct ASL hand shape clearly in the camera.
3. Capture the required number of samples.
4. Move to the next letter.
5. Repeat until all A-Z and `SPACE` classes are collected.

The collected samples are saved as `.npy` files:

```text
dataset/alphabet/A/0.npy
dataset/alphabet/B/0.npy
dataset/alphabet/C/0.npy
...
dataset/alphabet/SPACE/0.npy
```

Each `.npy` file contains 63 landmark values:

```text
21 hand landmarks × 3 coordinates (x, y, z) = 63 features
```

### Alphabet Training

Run:

```bash
python train_alphabet_model.py
```

The training script:

1. Loads all `.npy` samples from `dataset/alphabet/`.
2. Splits the data into training, validation, and testing sets.
3. Normalizes the features using `StandardScaler`.
4. Trains a TensorFlow/Keras neural network.
5. Uses callbacks such as EarlyStopping and learning-rate reduction to reduce overfitting.
6. Evaluates the model using validation/test accuracy and classification metrics.
7. Saves the alphabet runtime files to `static/model/`.

Generated files:

```text
static/model/alphabet_model.keras
static/model/alphabet_scaler.pkl
static/model/alphabet_label_map.json
```

Optional training outputs may include:

```text
static/model/alphabet_training_history.png
static/model/alphabet_confusion_matrix.png
static/model/alphabet_classification_report.txt
```

### Alphabet Mode Usage In Dashboard

1. Open `/dashboard`.
2. Click **Start Signing** to start the camera.
3. Click **Alphabet Mode: OFF** to turn it on.
4. Sign each letter clearly and hold it briefly.
5. The current buffer appears in the **Letters** display.
6. Sign `SPACE` to complete the word.
7. The completed word is spoken aloud and added to the live output.
8. Use **Clear Letters** to reset the current alphabet buffer if needed.

### Alphabet Mode Usage In Creator Mode

1. Open `/creator`.
2. Click **Start Recording**.
3. Click **Alphabet Mode: OFF** to enable alphabet spelling.
4. Sign letters one by one while recording.
5. Sign `SPACE` to complete each word.
6. Completed words appear in the live transcript and burned subtitles.
7. Generated TTS audio is added to the recording.
8. Stop recording, preview, save, or download the final video.

### Alphabet Mode Notes

- Keep the hand clearly visible in the camera frame.
- Use good lighting and a clean background.
- Keep a consistent distance from the camera.
- Hold each letter briefly so the smoothing buffer can stabilize the prediction.
- Some ASL letters have similar shapes, so more training samples may be needed for confusing classes.
- Dynamic ASL letters such as `J` and `Z` may be harder if the model is trained only on static landmarks.

## Backend APIs

### Detection And Auth

- `POST /api/detect`: predicts the sign or alphabet letter from a camera frame.
- `GET /login` and `POST /login`: authenticate the user.
- `/logout`: sign the user out.

When Alphabet Mode is disabled, `/api/detect` uses the main gesture model.
When Alphabet Mode is enabled, `/api/detect` uses the alphabet model.

### Alphabet APIs

#### Toggle Alphabet Mode

```http
POST /api/toggle-alphabet-mode
```

Request body:

```json
{
  "enable": null
}
```

Notes:

- `null` toggles the current mode.
- `true` enables Alphabet Mode.
- `false` disables Alphabet Mode.

Response example:

```json
{
  "success": true,
  "alphabet_mode_enabled": true,
  "message": "Alphabet mode enabled"
}
```

#### Get Alphabet Mode State

```http
GET /api/get-alphabet-mode
```

Response example:

```json
{
  "success": true,
  "alphabet_mode_enabled": true,
  "buffer": ["H", "E", "L"]
}
```

#### Clear Alphabet Buffer

```http
POST /api/clear-alphabet-buffer
```

Response example:

```json
{
  "success": true,
  "buffer": []
}
```

#### Alphabet Detection Response

When Alphabet Mode is enabled, `POST /api/detect` can return:

```json
{
  "success": true,
  "gesture": "A",
  "confidence": 0.95,
  "class": 0,
  "buffer": ["H", "E", "L"],
  "word": "HELLO",
  "should_speak": true
}
```

Fields:

- `gesture`: current detected letter or system state.
- `confidence`: model confidence score.
- `class`: predicted class index.
- `buffer`: current spelling buffer.
- `word`: current or completed word.
- `should_speak`: `true` only when a completed word should be spoken.

### Creator APIs

- `POST /api/creator/save-video`: save the WebM file with transcript and language.
- `POST /api/creator/tts`: generate an MP3 TTS file with gTTS.
- `GET /api/creator/get-videos`: list saved videos for the current user.
- `GET /api/creator/get-video/<filename>`: get metadata for one saved video.
- `DELETE /api/creator/delete-video/<filename>`: delete a saved video.

### History APIs

- `POST /api/save-sign`: save an actionable recognized sign.
- `GET /api/get-signs`: return the live sign history.
- `POST /api/clear-signs`: clear the live sign history.

## Runtime Files

### Gesture Model Files

The main gesture model runtime files must exist in `static/model/`:

```text
static/model/gesture_model.keras
static/model/scaler_v2.pkl
static/model/label_map_v2.json
```

### Alphabet Model Files

The Alphabet Mode runtime files must exist in `static/model/` after training:

```text
static/model/alphabet_model.keras
static/model/alphabet_scaler.pkl
static/model/alphabet_label_map.json
```

If these files are missing, Alphabet Mode cannot be enabled until `train_alphabet_model.py` is run successfully.

### Creator Files

- Video files: `static/videos/`
- Metadata file: `creator_videos.json`
- File naming pattern: `video_<username>_<timestamp>.webm`

### Account File

- `account_settings.json` stores user display-name and password-related settings.

## Supported Languages

Site language for the interface supports:

- English (`en`)
- Arabic (`ar`)
- French (`fr`)
- Spanish (`es`)

Voice language for speech output and Creator Mode TTS supports:

- English (`en`)
- Arabic (`ar`)
- French (`fr`)
- Spanish (`es`)

Alphabet Mode completed words are spoken using the selected speech language. In Creator Mode, completed words are sent to the TTS endpoint and added to video subtitles.

## Key Project Files

- `app.py`: backend routes, model loading, gesture detection, alphabet detection, creator APIs, and account flow.
- `collect_data_v2.py`: main gesture sample collection.
- `train_model_v2.py`: main gesture model training and export of runtime files.
- `collect_alphabet_data.py`: alphabet sample collection for A-Z and `SPACE`.
- `train_alphabet_model.py`: alphabet model training and export of runtime files.
- `templates/dashboard.html`: live detection page with camera selector, speech controls, and Alphabet Mode UI.
- `templates/creator.html`: Creator Mode interface with recording controls and Alphabet Mode toggle.
- `templates/account.html`: account settings page.
- `templates/login.html`: login page.
- `templates/welcome.html`: removed transition screen after login.
- `static/detection.js`: dashboard detection and speech logic.
- `static/alphabet_mode.js`: Alphabet Mode toggle, buffer display, and word-speaking logic.
- `static/camera-selector.js`: camera enumeration, camera switching, and persistence.
- `static/creator.js`: Creator Mode recording, subtitle rendering, translation, Alphabet Mode handling, and TTS flow.
- `static/style.css`: global site styling, dashboard UI, and Alphabet Mode styles.
- `static/creator.css`: Creator Mode styling and Alphabet Mode button styles.

## Setup And Run

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

If `requirements.txt` is missing or incomplete, install the core dependencies manually:

```bash
pip install flask tensorflow mediapipe opencv-python numpy pillow scikit-learn matplotlib seaborn gtts
```

### 2) Verify main gesture model files

Make sure the following files exist in `static/model/`:

```text
gesture_model.keras
scaler_v2.pkl
label_map_v2.json
```

If they are missing, collect gesture data and train the main gesture model:

```bash
python collect_data_v2.py
python train_model_v2.py
```

### 3) Prepare Alphabet Mode files

If you want to use Alphabet Mode, collect alphabet samples:

```bash
python collect_alphabet_data.py
```

Then train the alphabet model:

```bash
python train_alphabet_model.py
```

Verify that these files were created:

```text
static/model/alphabet_model.keras
static/model/alphabet_scaler.pkl
static/model/alphabet_label_map.json
```

### 4) Start the app

```bash
python app.py
```

### 5) Open the site

Open `http://localhost:5000` in your browser.

## Login Notes

- Set the initial password with the `SIGNA_PASSWORD` environment variable (or change it in `account_settings.json` after first run). Change it before deploying.
- The first successful username is saved as the display name unless the user changes it later from the account page.
- Account settings are stored in `account_settings.json`.

## Project Structure

```text
signa/
├── app.py
├── collect_data_v2.py
├── train_model_v2.py
├── collect_alphabet_data.py
├── train_alphabet_model.py
├── requirements.txt
├── account_settings.json
├── creator_videos.json
├── dataset/
│   ├── HELLO/
│   ├── GOODBYE/
│   ├── ... gesture folders
│   └── alphabet/
│       ├── A/
│       ├── B/
│       ├── C/
│       └── ... through Z and SPACE
├── templates/
│   ├── login.html
│   ├── dashboard.html
│   ├── account.html
│   └── creator.html
├── static/
│   ├── detection.js
│   ├── alphabet_mode.js
│   ├── camera-selector.js
│   ├── creator.js
│   ├── style.css
│   ├── creator.css
│   ├── model/
│   │   ├── gesture_model.keras
│   │   ├── scaler_v2.pkl
│   │   ├── label_map_v2.json
│   │   ├── alphabet_model.keras
│   │   ├── alphabet_scaler.pkl
│   │   └── alphabet_label_map.json
│   └── videos/
└── README.md
```

## Training Data Best Practices

### Gesture Mode

- Collect enough samples for each predefined sign.
- Include `NO_HAND` samples so the model can learn when no hand is visible.
- Use different lighting conditions and hand positions.
- Keep the camera distance similar to real use.

### Alphabet Mode

- Collect balanced samples for all A-Z and `SPACE` classes.
- Recommended starting point: at least 100-200 samples per class.
- More data may be needed for similar-looking letters such as `A`, `S`, `T`, `M`, and `N`.
- Keep `SPACE` balanced with the other classes so word completion works reliably.
- Capture from slightly different angles and distances.
- Test the trained model live, not only by looking at training accuracy.

### Expected Alphabet Accuracy Guide

| Samples Per Letter | Expected Result |
|---|---|
| 30 | Basic testing only |
| 50 | Can work, but may confuse similar letters |
| 100 | Better for demos |
| 200+ | Stronger and more stable |
| 500+ | Better if the samples are varied and clean |

Accuracy can appear very high during training if the train/test samples are too similar. The real test is live camera performance in different lighting and hand positions.

## Quick Troubleshooting

### General Issues

- Camera not opening: allow camera permission and close other apps that are using the camera.
- If the wrong camera is selected, open the camera button on the dashboard and choose a different device.
- Too many `LOW CONFIDENCE` results usually means the lighting or hand position needs to be improved.
- No creator audio usually means the browser audio is muted or internet access is unavailable for the gTTS request.
- Model load errors usually mean the files in `static/model/` are missing or incomplete.

### Alphabet Mode Issues

#### Alphabet Mode button does not work

- Run `python train_alphabet_model.py`.
- Check that these files exist:
  - `static/model/alphabet_model.keras`
  - `static/model/alphabet_scaler.pkl`
  - `static/model/alphabet_label_map.json`
- Restart the Flask server after training.

#### Letters are not recognized

- Make sure the hand is clearly visible.
- Improve lighting.
- Use a clean background.
- Hold each letter for a short moment.
- Retrain with more samples for weak classes.

#### Similar letters are confused

Some ASL letters are naturally similar in static form. Add more samples for confusing groups such as:

```text
A / S / T / M / N
U / V / R
C / O
D / I
```

#### Words are not spoken

- Make sure `SPACE` is recognized clearly.
- Check browser volume in Dashboard mode.
- Check Creator Mode audio/TTS if recording.
- Use the clear buffer button and try spelling the word again.

#### Training accuracy is 100%

High accuracy is not always bad, but it may mean the dataset is too easy or too similar across train/test splits. Test the model live with the webcam. If live performance is weak, collect more varied data and retrain.

## Notes About The UI

The current UI uses a three-color palette centered on Electric Blue, Yellow, and Dark Blue, and the language selector is standardized across the main pages. The dashboard camera selector, Creator Mode styling, and Alphabet Mode UI are isolated so they do not interfere with the detection loop.

Alphabet Mode uses a purple-highlighted toggle button when enabled. The current spelling buffer is shown in the UI so the user can see the letters before completing the word with `SPACE`.

## Future Enhancements

- Sentence prediction and autocorrect for Alphabet Mode.
- Punctuation signs such as period, comma, and question mark.
- Number recognition from 0-9 or 1-10.
- Better support for dynamic ASL letters such as `J` and `Z` using frame sequences.
- Word suggestions based on the current alphabet buffer.
- Custom vocabulary support.
- Multi-hand detection.
- Better offline TTS options for Creator Mode.

## Safety And Design Guarantees

- Gesture Mode and Alphabet Mode use separate models and scalers.
- Switching Alphabet Mode on/off does not require a page reload.
- Buffers are cleared when changing modes to reduce wrong output.
- System gestures are ignored in spoken output and history.
- Creator videos are associated with the logged-in user.
- Account settings are stored locally in `account_settings.json`.
