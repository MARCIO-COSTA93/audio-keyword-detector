# Audio Keyword Detector

Keyword spotting system using YAMNet (MobileNetV1-based CNN) via TensorFlow Hub for audio event classification. Implements sliding window analysis over audio spectrograms to detect acoustic patterns — the core technique behind wake word detection systems.

## Project Overview

This project demonstrates practical implementation of audio signal processing and deep learning for keyword detection, directly applicable to voice assistant systems and embedded keyword spotting (KWS) applications.

**Key Features:**
- Pre-trained YAMNet model (521 audio event classes) via TensorFlow Hub
- Audio preprocessing with librosa (16kHz normalization, spectrogram generation)
- Sliding window analysis (0.96s windows, 0.48s hop) for temporal classification
- Support for multiple audio formats (WAV, OGG, OPUS)
- Real-time audio classification pipeline

## Technical Stack

- **Framework:** TensorFlow 2.15 + TensorFlow Hub
- **Audio Processing:** librosa, soundfile
- **Architecture:** YAMNet (MobileNetV1 CNN for audio)
- **Python:** 3.11+

## Installation
```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/audio-keyword-detector.git
cd audio-keyword-detector

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

## Usage
```python
python classify_audio.py --audio path/to/audio.wav
```

## How It Works

1. **Audio Loading:** Load audio file and resample to 16kHz mono
2. **Preprocessing:** Convert to spectrogram representation
3. **Model Inference:** YAMNet CNN processes audio through sliding windows
4. **Classification:** Extract top-N predicted audio events with confidence scores

## Architecture
```
Audio Input (16kHz) → Sliding Windows (0.96s) → YAMNet CNN → Event Classification
```

YAMNet uses MobileNetV1 depthwise separable convolutions optimized for mobile/edge deployment — critical for embedded KWS systems.

## Background

Developed as part of hands-on study in audio signal processing and deep learning for speech recognition applications. Based on practical implementation from AI Applied to Computer Vision course (QualiFacti/FACTI, 240h).

## License

MIT License - Free for educational and commercial use.

## Author

**Marcio da Costa Oliveira**
- LinkedIn: [linkedin.com/in/marcio-costa-oliveira](https://linkedin.com/in/marcio-costa-oliveira)
- Lattes: [lattes.cnpq.br/5437013943315730](http://lattes.cnpq.br/5437013943315730)

---

*Keyword Spotting | Audio Classification | TensorFlow | Deep Learning*
