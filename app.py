import streamlit as st
import numpy as np
import joblib
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import VGG19
from tensorflow.keras.applications.vgg19 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

# ==========================================
# CONFIGURATION
# ==========================================
MODEL_FILE_PATH = "iris_vgg19_rf2.pkl"   # Trained ML model (XGBoost, SVM, etc.)
MODEL_TYPE = "classification"       # "classification" or "regression"
INPUT_MODE = "image"                # "image" or "manual"
CLASS_NAMES = ["Setosa", "Versicolor", "Virginica"]
IMG_SIZE = 224  # VGG19 input size

st.set_page_config(page_title="Iris Image Classifier!", page_icon="🌸")

# ==========================================
# LOAD MODEL & FEATURE EXTRACTOR
# ==========================================
@st.cache_resource
def load_ml_model(path):
    try:
        return joblib.load(path)
    except Exception as e:
        st.error(f"Error loading ML model: {e}")
        return None

@st.cache_resource
def load_vgg19():
    base_model = VGG19(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base_model.trainable = False
    return base_model

vgg_model = load_vgg19()
ml_model = load_ml_model(MODEL_FILE_PATH)

# ==========================================
# FEATURE EXTRACTION
# ==========================================
def extract_features(image: Image.Image):
    """Extract VGG19 embeddings from an image"""
    image = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = img_to_array(image)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    features = vgg_model.predict(img_array, verbose=0)
    return features.flatten().reshape(1, -1)

# ==========================================
# STREAMLIT UI
# ==========================================
st.title("🌸 Iris Flower Classifier (VGG19 Features)")

if ml_model is None:
    st.warning("ML model not loaded. Check file path.")
else:
    input_data = None
    
    if INPUT_MODE == "image":
        st.write("### Upload an Iris flower image")
        uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
        
        if uploaded_file:
            col1, col2 = st.columns([1,1])
            with col1:
                img = Image.open(uploaded_file).convert("RGB")
                st.image(img, caption="Uploaded Image", use_column_width="content")
            with col2:
                input_data = extract_features(img)
                st.success("✅ Features extracted using VGG19")
                st.write(f"Feature vector shape: {input_data.shape}")
    
    elif INPUT_MODE == "manual":
        st.write("### Manual input mode (for tabular features)")
        st.warning("Currently using image mode only for VGG19 embeddings.")
    
    # --- PREDICTION ---
    if input_data is not None and st.button("Predict"):
        try:
            prediction = ml_model.predict(input_data)[0]
            
            st.divider()
            st.subheader("🎯 Prediction Result")
            
            if MODEL_TYPE == "classification":
                if isinstance(prediction, (int, np.integer)) and CLASS_NAMES:
                    result_text = CLASS_NAMES[prediction]
                else:
                    result_text = str(prediction)
                st.success(f"**Predicted Class:** {result_text}")
                if hasattr(ml_model, "predict_proba"):
                    proba = ml_model.predict_proba(input_data)[0]
                    st.bar_chart(proba, height=150)
            else:
                st.success(f"**Predicted Value:** {prediction:.4f}")
            
        except Exception as e:
            st.error(f"Prediction failed: {e}")
