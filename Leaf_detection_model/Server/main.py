import io
import os

import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf

app = FastAPI(
    title="Leaf Detection Backend API",
    description="FastAPI service serving a Deep Learning .h5 model for leaf disease/type identification."
)

# Enable CORS for React Frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173/"],  # Replace with specific React URL like ["http://localhost:5173"] in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration Variables
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH_CANDIDATES = [
    os.environ.get("MODEL_PATH"),
    os.path.join(BASE_DIR, "best_model.h5"),
    os.path.join(BASE_DIR, "models", "leaf_model.h5"),
]
IMAGE_SIZE = (224, 224)  # Update this to match your specific model input size (e.g., 224, 256, etc.)

# Define hardcoded list of class names exactly matching your model's dense output indices
CLASS_NAMES = [
    "Apple_Healthy", "Apple_Scab", 
    "Tomato_Healthy", "Tomato_Early_Blight", "Tomato_Late_Blight",
    "Grape_Healthy", "Grape_Black_Rot"
]

model = None
model_path = None


def resolve_model_path() -> str:
    """Find the first available model file from the configured candidates."""
    for candidate in MODEL_PATH_CANDIDATES:
        if candidate and os.path.exists(candidate):
            return candidate

    raise FileNotFoundError(
        "Missing model file. Expected one of: "
        + ", ".join(path for path in MODEL_PATH_CANDIDATES if path)
    )

@app.on_event("startup")
def load_deep_learning_model():
    """Loads the .h5 model during application startup initialization."""
    global model, model_path
    
    try:
        model_path = resolve_model_path()
        model = tf.keras.models.load_model(model_path)
        print("Successfully loaded pre-trained .h5 leaf detection model.")
    except Exception as e:
        print(f"Failed loading TensorFlow model: {str(e)}")
        raise e

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Reads incoming bytes, resizes, and normalizes the matrix for model ingestion."""
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize(IMAGE_SIZE)
        img_array = np.array(img)
        
        # Scaling/Normalization (adjust based on your model training configuration: e.g., /255.0)
        img_array = img_array / 255.0  
        img_array = np.expand_dims(img_array, axis=0) # Add batch size dimension [1, H, W, C]
        return img_array
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image processing pipeline: {str(e)}")

### API Endpoints Specification

@app.get("/api/health")
def health_check():
    """
    Endpoint 1: System Health Check
    Returns backend operational status and verification of model loading state.
    """
    if model is None:
        return {"status": "unhealthy", "model_loaded": False, "message": "Model is not initialized."}
    return {"status": "healthy", "model_loaded": True, "message": "System is operational."}

@app.get("/api/classes")
def get_supported_classes():
    """
    Endpoint 2: Available Labels
    Returns a array list of target plant/disease categories that the backend handles.
    """
    return {"supported_classes": CLASS_NAMES}

@app.post("/api/predict")
async def predict_leaf(file: UploadFile = File(...)):
    """
    Endpoint 3: Image Classification Evaluation
    Accepts raw multipart form image files, computes classification logic, and sends label index strings back.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model is currently offline or uninitialized.")
        
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Provided document format must be a standard valid image.")
    
    # Read image contents safely
    contents = await file.read()
    processed_image = preprocess_image(contents)
    
    # Execute Model Inference
    predictions = model.predict(processed_image)
    predicted_class_idx = np.argmax(predictions[0])
    confidence_score = float(predictions[0][predicted_class_idx])
    
    # Ensure prediction index maps correctly within established target list boundary bounds
    if predicted_class_idx >= len(CLASS_NAMES):
        predicted_label = "Unknown_Condition"
    else:
        predicted_label = CLASS_NAMES[predicted_class_idx]
        
    return {
        "prediction": predicted_label,
        "confidence": round(confidence_score * 100, 2)
    }