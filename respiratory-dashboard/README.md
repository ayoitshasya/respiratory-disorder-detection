# PulmoScan — Respiratory Disease Detection Dashboard

React frontend + Flask REST API for lung auscultation analysis.

## Architecture

```
respiratory-dashboard/
├── backend/
│   ├── app.py              ← Flask API (audio processing + model inference)
│   └── requirements.txt
└── frontend/
    ├── src/
    │   ├── App.jsx         ← Main dashboard shell
    │   ├── App.css         ← Dark clinical theme
    │   └── components/
    │       ├── UploadZone.jsx      ← Drag-and-drop .wav upload
    │       ├── WaveformViewer.jsx  ← Canvas waveform animation
    │       ├── SpectrogramViewer.jsx ← Mel spectrogram image
    │       ├── PredictionPanel.jsx ← Disease probabilities + circular gauge
    │       ├── MetadataBar.jsx     ← Audio stats bar
    │       └── StatusBadge.jsx     ← Live pipeline status
    ├── index.html
    ├── package.json
    └── vite.config.js
```

## API Flow

```
POST /api/analyze (multipart .wav)
  └─ librosa.load()
  └─ melspectrogram() → PNG image (base64) + raw matrix
  └─ extract_features() → model input tensor
  └─ run_model() → probabilities per disease class
  └─ JSON response → React frontend
```

## Setup

### 1. Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py                     # starts on http://localhost:5000
```

### 2. Frontend

```bash
cd frontend
npm install
npm run dev                       # starts on http://localhost:3000
```

## Live ESP32 device (proof of concept)

The **Live device** tab shows the MAX30102 (PPG, HR, SpO2) and ICS-43434 microphone level live, and can record a
clip from the ESP32 microphone and send it through the same visualise + predict path as an uploaded file.
The ESP32 only senses and streams over the **USB cable**; the model runs on the laptop. No Wi-Fi is used.

1. Flash `LY_Project_hardware/poc_firmware/pulmoscan_usb/pulmoscan_usb.ino` (Arduino IDE, esp32 core 3.x), 921600 baud.
2. Close the Arduino Serial Monitor/Plotter (only one program can hold the COM port).
3. `pip install -r requirements.txt` (adds pyserial), start the backend and frontend as below, open the
   **Live device** tab, pick the COM port (auto-selected when exactly one USB-serial adapter is present),
   press **Capture & analyse**.

Backend bridge: `backend/device_api.py` (`/api/device/ports`, `/config`, `/live`, `/clip`). Environment variables:
`PULMOSCAN_DEVICE_PORT` (e.g. `COM5`) and `PULMOSCAN_BAUD` (default 921600, must match the sketch).
The wire protocol is documented at the top of the sketch.

## Plugging in Your Model

Open `backend/app.py` and replace the `run_model()` function:

### PyTorch example
```python
import torch

_model = None
def get_model():
    global _model
    if _model is None:
        _model = torch.load("your_model.pt", map_location="cpu")
        _model.eval()
    return _model

def run_model(features):
    model = get_model()
    # features shape: (128, time_frames)
    tensor = torch.FloatTensor(features).unsqueeze(0).unsqueeze(0)  # (1,1,128,T)
    with torch.no_grad():
        logits = model(tensor)
    probs = torch.softmax(logits, dim=1).squeeze().numpy()
    return probs.tolist()
```

### TensorFlow/Keras example
```python
import tensorflow as tf
import numpy as np

_model = None
def get_model():
    global _model
    if _model is None:
        _model = tf.keras.models.load_model("your_model.h5")
    return _model

def run_model(features):
    model = get_model()
    inp = np.expand_dims(np.expand_dims(features, 0), -1)  # (1,128,T,1)
    probs = model.predict(inp, verbose=0)[0]
    return probs.tolist()
```

## Updating Disease Classes

Edit the `DISEASE_CLASSES` list in `app.py` to match your model's output order:

```python
DISEASE_CLASSES = [
    "Healthy",
    "COPD",
    "Pneumonia",
    # ... your classes
]
```

Then update the `SEVERITY` map in `PredictionPanel.jsx` to add colors and risk labels.

## API Response Schema

```json
{
  "success": true,
  "metadata": {
    "filename": "patient_01.wav",
    "duration_s": 10.0,
    "sample_rate": 22050,
    "rms_energy": 0.0412,
    "zero_crossing_rate": 0.0831
  },
  "waveform": {
    "times": [0.0, 0.01, ...],
    "amplitudes": [0.003, -0.012, ...]
  },
  "mel_spectrogram_image": "<base64 PNG>",
  "predictions": [
    { "disease": "COPD", "probability": 0.72 },
    { "disease": "Healthy", "probability": 0.15 },
    ...
  ],
  "top_prediction": { "disease": "COPD", "probability": 0.72 }
}
```

## Disclaimer

For research and development use only. Not a substitute for clinical diagnosis.
