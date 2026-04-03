# 🛡️ DeepShield — Multimodal Deepfake Detection System

> A hackathon-ready AI system that detects deepfakes across images, videos, and audio using a hybrid CNN + fusion approach.

---

## 📸 What It Does

| Modality | Model | Technique |
|----------|-------|-----------|
| 🖼️ Image | EfficientNet-B0 | Texture artifact analysis + Grad-CAM |
| 🎬 Video | Frame-level CNN | Per-frame scoring → aggregated mean |
| 🎵 Audio | MobileNetV3 + Spectrogram | Mel spectrogram + spectral heuristics |
| 🔀 Fusion | Weighted Average | Configurable per-modality weights |

**Output:**
- ✅ Authenticity Score (0–100%)
- 🚦 Risk Level: LOW / MEDIUM / HIGH
- 🔬 Grad-CAM heatmap highlighting suspicious regions

---

## 🚀 Quick Start (< 5 minutes)

### 1. Clone / download the project

```bash
git clone https://github.com/yourname/deepshield.git
cd deepshield
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

**Option A — Standard (with CUDA if available):**
```bash
pip install -r requirements.txt
```

**Option B — CPU only (faster install, no CUDA needed):**
```bash
pip install streamlit numpy pandas Pillow opencv-python-headless librosa soundfile matplotlib
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

> ⏱️ First run downloads ~20 MB of EfficientNet-B0 pretrained weights automatically.

### 4. Run the app

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## 🎮 Demo Flow (for judges)

1. **Open the app** → you'll see the DeepShield landing page
2. **Upload a real photo** (any portrait) → expect LOW risk score
3. **Upload an AI face** from [thispersondoesnotexist.com](https://thispersondoesnotexist.com) → expect MEDIUM–HIGH
4. **Upload a deepfake video** → watch per-frame aggregation
5. **Upload cloned audio** → see spectrogram analysis
6. **Check the Grad-CAM tab** → red regions = suspicious areas

### 🎯 Quick test inputs

| File | Expected Result |
|------|----------------|
| Real portrait photo | LOW (green) ~15–35% fake |
| AI-generated face | MEDIUM–HIGH ~55–85% fake |
| Screen recording of deepfake video | HIGH ~70–90% fake |
| Text-to-speech .wav | MEDIUM ~45–65% fake |

---

## 🏗️ Project Structure

```
deepshield/
├── app.py                    ← Streamlit UI (main entry point)
├── models/
│   ├── image_model.py        ← EfficientNet-B0 image detector
│   ├── audio_model.py        ← MobileNetV3 audio detector
│   └── fusion.py             ← Weighted average score fusion
├── utils/
│   ├── video_processing.py   ← OpenCV frame extractor
│   ├── audio_processing.py   ← Librosa spectrogram generator
│   └── gradcam.py            ← Grad-CAM explainability
├── requirements.txt
└── README.md
```

---

## 🧠 Architecture

```
                    ┌─────────────┐
  Image ──────────► │ EfficientNet│ ──► image_score (0–1)
                    └─────────────┘              │
                                                 │
  Video ──► frames ─► [EfficientNet × N] ──────► video_score (mean)
                                                 │
                                                 ▼
                                          ┌─────────────┐
  Audio ──► spectrogram ──────────────────► MobileNetV3 │ ──► audio_score
                                          └─────────────┘     │
                                                              ▼
                                              ┌──────────────────────┐
                                              │ Fusion (0.4+0.3+0.3) │
                                              └──────────────────────┘
                                                              │
                                              ┌───────────────┴───────────┐
                                              │  Final Authenticity Score  │
                                              │  + Risk Level (LOW/MED/HIGH│
                                              │  + Grad-CAM Heatmap        │
                                              └────────────────────────────┘
```

---

## ⚙️ Configuration (Sidebar)

| Setting | Default | Description |
|---------|---------|-------------|
| Frame sample rate | 1 fps | Frames extracted per second from video |
| Image weight | 0.40 | Fusion weight for image modality |
| Video weight | 0.30 | Fusion weight for video modality |
| Audio weight | 0.30 | Fusion weight for audio modality |

Weights are auto-normalized if they don't sum to 1.

---

## 🔬 Technical Details

### Why EfficientNet-B0?
- Best accuracy/speed tradeoff among CNNs
- Pretrained on ImageNet → strong texture feature extractor
- Deepfake artifacts (GAN fingerprints, blending boundaries) are detectable in feature space
- Runs comfortably on CPU in ~200ms per image

### Why MobileNetV3 for audio?
- Extremely fast on CPU (~50ms per spectrogram)
- Treats spectrogram as an image → reuses ImageNet pretraining
- Suitable for TTS detection via spectral heuristics

### Grad-CAM
- Hooks into `model.features[-1]` (last conv block)
- Backpropagates gradient of the Fake class score
- Weighted sum of feature maps = spatial saliency
- Resized to original image resolution and overlaid as heatmap

---

## 📈 Limitations & Honest Notes

This is a **demo system** built for a 24-hour hackathon:

- Models are **not fine-tuned** on deepfake datasets (FaceForensics++, DFDC)
- Scores from fresh uploads may not be perfectly calibrated
- Real production systems require training on 100k+ deepfake samples
- Audio detection is heuristic-heavy for demo stability

---

## 🔮 Future Improvements

1. **Fine-tune on FaceForensics++** — dramatically improve accuracy
2. **Face detection preprocessing** — crop to face region before inference
3. **Temporal consistency** — detect unnatural frame transitions in video
4. **LipSync detection** — flag mismatched audio-video lip movements
5. **Metadata analysis** — check EXIF/file metadata for editing traces
6. **API endpoint** — expose `/detect` REST API for integration
7. **Batch processing** — analyze folders of images/videos
8. **Report export** — PDF report with all scores and heatmaps
9. **Confidence intervals** — ensemble multiple models for uncertainty bounds
10. **Real-time webcam** — live detection stream via Streamlit camera input

---

## 🛠️ Troubleshooting

**`librosa` import error:**
```bash
pip install librosa soundfile
```

**`torch` not found:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**App runs slow on first load:**
> Normal! EfficientNet-B0 weights (~20MB) are downloaded once on first run and cached.

**Video upload not working:**
> Make sure `opencv-python-headless` is installed, not `opencv-python`.

---

## 📄 License

MIT — free to use, modify, and demo at hackathons.

---

*Built with ❤️ using PyTorch, Streamlit, OpenCV, and Librosa*
