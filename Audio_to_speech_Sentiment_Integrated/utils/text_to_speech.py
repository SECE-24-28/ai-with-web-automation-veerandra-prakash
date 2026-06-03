from transformers import pipeline

tts = pipeline(
    "text-to-speech",
    model="microsoft/speecht5_tts"
)

audio = tts(
    "The sentiment of the given speech is positive"
)