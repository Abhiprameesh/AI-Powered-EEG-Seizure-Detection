# AI-Powered EEG Seizure Detection 🧠

This project is a multi-model machine learning application built with Python and Streamlit to analyze raw EEG (Electroencephalogram) signals and detect potential seizures or abnormal brain activity.

## Team Members
* **Abhinand** - Random Forest Classifier
* **Shraddha** - Support Vector Machine (SVM)
* **Rumana** - Gradient Boosting Classifier

## Features
* **Multi-Model Support:** Dynamically switch between three different machine learning models to analyze the data.
* **Advanced Feature Extraction:** The pipeline extracts 8 powerful time-domain and frequency-domain features (including Energy, Peak-to-Peak, Mobility, and Fast Fourier Transform) per segment, resulting in high accuracy (>90%).
* **Interactive UI:** Built with Streamlit, allowing users to upload `.txt` EEG files, visualize the raw signals interactively, and view instant prediction confidence scores.

## Installation & Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/Abhiprameesh/AI-Powered-EEG-Seizure-Detection.git
   cd AI-Powered-EEG-Seizure-Detection
   ```

2. **Install Dependencies**
   Make sure you have Python installed, then install the required packages:
   ```bash
   pip install streamlit numpy matplotlib scikit-learn joblib
   ```

3. **Train the Models**
   Before running the app, you need to train the models to generate the `.pkl` files and the feature scaler:
   ```bash
   python model.py
   ```

4. **Run the Application**
   ```bash
   streamlit run app.py
   ```

## Dataset
The code expects a structured dataset (e.g., the Bonn EEG dataset) organized into subfolders (`Z`, `O`, `N`, `F`, `S`) representing different states:
*   `Z`, `O` -> Normal
*   `N`, `F` -> Abnormal (Interictal)
*   `S` -> Seizure (Ictal)

*(Note: The raw dataset and the generated `.pkl` model files are ignored in Git to prevent uploading massive files to the repository.)*
