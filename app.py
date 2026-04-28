import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

# 1. Set page configuration for a cleaner UI
st.set_page_config(page_title="AI EEG Seizure Detection", page_icon="🧠", layout="centered")

@st.cache_resource
def load_model(model_name):
    """Loads the trained machine learning model from disk."""
    model_files = {
        "Random Forest (Abhinand)": "rf_model.pkl",
        "Support Vector Machine (Shraddha)": "svm_model.pkl",
        "Gradient Boosting (Rumana)": "gb_model.pkl"
    }
    
    filename = model_files.get(model_name)
    if not filename:
        return None, None
        
    try:
        data = joblib.load(filename)
        if isinstance(data, dict):
            return data.get('model'), data.get('accuracy')
        else:
            return data, None
    except FileNotFoundError:
        return None, None

@st.cache_resource
def load_scaler():
    """Loads the fitted feature scaler."""
    try:
        return joblib.load("scaler.pkl")
    except FileNotFoundError:
        return None

def preprocess_and_extract_features(signal, window_size=100):
    """
    Takes an uploaded raw signal, segments it, 
    and extracts 8 advanced features for each segment.
    """
    X_features = []
    
    # Segment the signal and extract features for each window
    for i in range(0, len(signal) - window_size + 1, window_size):
        segment = signal[i:i + window_size]
        features = [
            np.mean(segment),
            np.std(segment),
            np.max(segment),
            np.min(segment),
            np.sum(segment**2), # Energy
            np.max(segment) - np.min(segment), # Peak-to-Peak
            np.mean(np.abs(np.diff(segment))), # Mobility
            np.mean(np.abs(np.fft.fft(segment))) # Frequency Magnitude
        ]
        X_features.append(features)
        
    return np.array(X_features)

# 2. Main UI Layout
st.title("🧠 AI-Powered EEG Seizure Detection")
st.markdown("""
This application uses Machine Learning to analyze raw EEG signals 
and detect potential seizures or abnormal brain activity. Select a model from the sidebar to begin.
""")
st.divider()

# Model Selection Sidebar
st.sidebar.header("⚙️ Model Configuration")
selected_model_name = st.sidebar.selectbox(
    "Select Model for Prediction:",
    ("Random Forest (Abhinand)", "Support Vector Machine (Shraddha)", "Gradient Boosting (Rumana)")
)

# Load the saved model
model, model_accuracy = load_model(selected_model_name)

if model is None:
    st.error(f"Model file for '{selected_model_name}' not found! Please run `python model.py` first to train and save the models.")
else:
    if model_accuracy is not None:
        st.sidebar.markdown(f"### 📊 Model Performance\n**Test Accuracy:** `{model_accuracy * 100:.2f}%`")

    # 3. File uploader for user to upload a .txt EEG file
    uploaded_file = st.file_uploader("Upload an EEG signal file (.txt)", type=["txt"])
    
    if uploaded_file is not None:
        try:
            # Read and parse the uploaded text file
            content = uploaded_file.read().decode('utf-8')
            # Convert text values to an array of floats
            signal = np.array([float(x.strip()) for x in content.split() if x.strip()])
            
            if len(signal) == 0:
                st.warning("The uploaded file appears to be empty or invalid.")
            else:
                st.success(f"File uploaded successfully! Loaded {len(signal)} data points.")
                
                # 4. Plot the EEG signal using matplotlib
                st.subheader("📊 EEG Signal Visualization")
                fig, ax = plt.subplots(figsize=(10, 3))
                ax.plot(signal, color="#1f77b4", linewidth=0.8)
                ax.set_title("Raw EEG Signal")
                ax.set_xlabel("Time (Samples)")
                ax.set_ylabel("Amplitude")
                # Hide grid lines for cleaner look
                ax.grid(True, linestyle='--', alpha=0.5) 
                st.pyplot(fig)
                
                # Analyze signal button
                if st.button("🔍 Analyze Signal"):
                    with st.spinner("Processing signal and running predictions..."):
                        # 5. Preprocess and extract features
                        X_test = preprocess_and_extract_features(signal)
                        
                        if len(X_test) > 0:
                            # 6. Scale the features and Predict class
                            scaler = load_scaler()
                            if scaler is not None:
                                X_test = scaler.transform(X_test)
                                
                            predictions = model.predict(X_test)
                            probabilities = model.predict_proba(X_test)
                            
                            # Aggregate segment predictions to get a final diagnosis
                            # Logic: If any segment indicates a seizure (2), flag as Seizure.
                            # Otherwise, if any indicates abnormal (1), flag as Abnormal.
                            # Else, Normal.
                            if 2 in predictions:
                                final_pred = 2
                            elif 1 in predictions:
                                final_pred = 1
                            else:
                                final_pred = 0
                                
                            # Calculate prediction confidence
                            if hasattr(model, 'classes_'):
                                class_idx = np.where(model.classes_ == final_pred)[0][0]
                                confidence = np.max(probabilities[:, class_idx])
                            else:
                                confidence = 0.0
                                
                            st.subheader("🩺 Prediction Results")
                            
                            # 7. Display output based on rules
                            if final_pred == 0:
                                st.info("✅ **Normal Activity** - No anomalies detected in the brain waves.")
                            elif final_pred == 1:
                                st.warning("⚠️ **Abnormal Brain Activity** - Potential irregularities found, but not a seizure.")
                            elif final_pred == 2:
                                st.error("🚨 **⚠️ Seizure Detected** - Seizure activity found in the EEG signal!")
                                
                            st.metric("Prediction Confidence", f"{confidence * 100:.2f}%")
                                
                        else:
                            st.warning("Signal is too short to segment and analyze.")
                            
        except Exception as e:
            st.error(f"An error occurred while processing the file: {e}")
