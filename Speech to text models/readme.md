`Speech to text models`

```markdown
# Speech to Text (STT) Models Benchmarking & Fine-Tuning

A repository dedicated to exploring, benchmarking, and fine-tuning state-of-the-art Automatic Speech Recognition (ASR) architectures for optimal transcription accuracy.

---

## ⚙️ Project Workflow

1. **Audio Normalization:** Standardizes sampling rates (typically to 16kHz) and converts multi-channel audio to mono.
2. **Model Evaluation / Selection:** Benchmarks multiple state-of-the-art models (Whisper, Wav2Vec2, DeepSpeech) against a baseline validation dataset.
3. **Fine-Tuning (Optional):** Retrains top-performing models on domain-specific audio (e.g., medical, legal, or accented speech) using Word Error Rate (WER) as the primary evaluation metric.
4. **Quantization & Optimization:** Optimizes the final model weights (e.g., ONNX runtime or INT8 quantization) for faster inference speeds.

---

## 🛠️ Tech Stack

* **Programming Language:** Python 3.10+
* **Core Frameworks:** Hugging Face `transformers`, `datasets`, PyTorch
* **Models Explored:** OpenAI Whisper (Base/Large), Facebook Wav2Vec2
* **Evaluation Metrics:** JiWER (Word Error Rate - WER, Character Error Rate - CER)
* **Optimization:** ONNX, TensorRT

---

## 🚀 Getting Started

### Evaluation
Compare the Word Error Rate across deployed models:
```bash
python evaluate.py --dataset path/to/test_audio/