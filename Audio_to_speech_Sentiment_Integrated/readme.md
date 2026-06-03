# Audio to Speech Sentiment Integrated System

An end-to-end pipeline that takes an incoming audio file, processes it, converts the spoken content into text, and performs real-time sentiment analysis to determine the emotional tone of the speaker.

---

## ⚙️ Project Workflow

1. **Audio Ingestion:** Accepts various audio formats (`.mp3`, `.wav`, `.m4a`).
2. **Preprocessing & Feature Extraction:** Normalizes volume, reduces background noise, and segments audio chunks if necessary.
3. **Speech-to-Text (STT) Conversion:** Passes processed audio through an ASR (Automatic Speech Recognition) model to generate highly accurate text transcripts.
4. **Sentiment Analysis Pipeline:** Feeds the generated text transcript into a Natural Language Processing (NLP) model to extract sentiment polarity (Positive, Negative, Neutral) and confidence scores.
5. **Output Generation:** Outputs a structured JSON object or dashboard view containing the transcript, overall sentiment label, and emotion breakdown.

---

## 🛠️ Tech Stack

* **Programming Language:** Python 3.10+
* **Audio Processing:** Librosa, PyAudio, SoundFile
* **Speech Recognition:** OpenAI Whisper / Hugging Face Transformers (`Wav2Vec2`)
* **NLP & Sentiment Analysis:** Hugging Face `transformers` (BERT / RoBERTa fine-tuned for sentiment) or VADER Sentiment
* **Deployment/UI (Optional):** Streamlit / FastAPI

---

## 🚀 Getting Started

### Prerequisites
Ensure you have FFmpeg installed on your system for audio conversions.

### Installation
```bash
pip install -r requirements.txt


python main.py --input path/to/audio.wav