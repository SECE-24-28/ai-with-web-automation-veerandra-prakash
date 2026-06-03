import streamlit as st
import whisper
import torch
from transformers import pipeline
import os

# Set up page configuration
st.set_page_config(
    page_title="AI Audio Processing Suite",
    page_icon="🎙️",
    layout="wide"
)

# ----------------------------------------------------------------------
# Model Caching (Prevents reloading models on every user interaction)
# ----------------------------------------------------------------------
@st.cache_resource
def load_whisper_model():
    # 'base' strikes a good balance between speed and accuracy
    return whisper.load_model("base")

@st.cache_resource
def load_sentiment_pipeline():
    # Utilizing a fast, accurate DistilBERT model fine-tuned for sentiment
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

# Initialize models
with st.spinner("Loading AI Models... Please wait (this may take a minute on first run)"):
    stt_model = load_whisper_model()
    sentiment_analyzer = load_sentiment_pipeline()

# ----------------------------------------------------------------------
# Sidebar Navigation
# ----------------------------------------------------------------------
st.sidebar.title("🎙️ Audio AI Suite")
app_mode = st.sidebar.radio("Choose Project Interface:", ["Speech to Text Only", "Audio to Speech Sentiment Integrated"])

# ----------------------------------------------------------------------
# Helper Function: Process Audio Transcription
# ----------------------------------------------------------------------
def transcribe_audio(file_path):
    result = stt_model.transcribe(file_path)
    return result["text"]

# ----------------------------------------------------------------------
# Interface 1: Speech to Text Models
# ----------------------------------------------------------------------
if app_mode == "Speech to Text Only":
    st.title("🗣️ Standalone Speech to Text")
    st.write("Upload an audio file to convert spoken words into clean text using OpenAI's Whisper.")
    
    uploaded_file = st.file_uploader("Upload Audio File", type=["wav", "mp3", "m4a", "ogg"])
    
    if uploaded_file is not None:
        st.audio(uploaded_file, format="audio/wav")
        
        if st.button("Transcribe Audio"):
            with st.spinner("Transcribing..."):
                # Save uploaded file temporarily
                temp_filename = f"temp_{uploaded_file.name}"
                with open(temp_filename, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # Perform transcription
                try:
                    transcript = transcribe_audio(temp_filename)
                    st.success("Transcription Complete!")
                    st.text_area("Generated Text:", value=transcript, height=200)
                except Exception as e:
                    st.error(f"An error occurred during transcription: {e}")
                finally:
                    # Cleanup temporary file
                    if os.path.exists(temp_filename):
                        os.remove(temp_filename)