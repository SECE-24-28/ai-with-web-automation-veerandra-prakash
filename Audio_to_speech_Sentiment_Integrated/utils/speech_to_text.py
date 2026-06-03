from transformers import pipeline

asr = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-base"
)

result = asr("audio.wav")

print(result["text"])