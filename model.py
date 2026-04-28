import os
import glob
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data(dataset_path="Dataset", window_size=100):
    """
    Loads EEG data from folders Z, O, N, F, S.
    Assigns labels: Z, O -> 0; N, F -> 1; S -> 2.
    Preprocesses by normalizing, segmenting, and extracting features.
    """
    # 1. Define the label mapping according to the requirements
    label_map = {
        'Z': 0, 'O': 0,  # Normal
        'N': 1, 'F': 1,  # Abnormal
        'S': 2           # Seizure
    }
    
    X = [] # List to hold our features
    y = [] # List to hold our labels
    
    # 2. Loop through each folder defined in our label_map
    for folder, label in label_map.items():
        folder_path = os.path.join(dataset_path, folder)
        
        # Check if folder exists
        if not os.path.exists(folder_path):
            print(f"Warning: Folder {folder_path} not found. Skipping...")
            continue
            
        # Get all .txt files inside the folder
        file_patterns = os.path.join(folder_path, "*.txt")
        files = glob.glob(file_patterns)
        
        # 3. Process each .txt file
        for file in files:
            try:
                # Read signal data from text file
                signal = np.loadtxt(file)
            except Exception as e:
                print(f"Error reading {file}: {e}")
                continue
                
            # Note: We removed per-file normalization here because it destroys 
            # the massive amplitude differences between normal and seizure signals.
            
            # 4. Segment the signal and extract advanced features
            # We slide across the signal and take chunks of 'window_size'
            for i in range(0, len(signal) - window_size + 1, window_size):
                segment = signal[i:i + window_size]
                
                # Extract 8 powerful features from this segment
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
                
                # Append to our dataset
                X.append(features)
                y.append(label)
                
    # Convert lists to NumPy arrays before returning
    return np.array(X), np.array(y)

def train_and_save_model():
    """
    Main function to run the training pipeline and save the models.
    """
    print("Loading and preprocessing data...")
    # Assuming dataset is in a folder named 'Dataset'
    X, y = load_and_preprocess_data(dataset_path="Dataset", window_size=100)
    
    if len(X) == 0:
        print("No data found! Please ensure your data is inside the 'Dataset' folder.")
        return
        
    print(f"Data loaded successfully! Extracted {len(X)} segments.")
    
    # 6. Split data and apply Global Feature Scaling
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the scaler so app.py can use it
    joblib.dump(scaler, "scaler.pkl")
    print("\nFeature Scaler saved as 'scaler.pkl'")
    
    # --- Model 1: Random Forest (Abhinand) ---
    print("Training Random Forest Classifier (Abhinand's Model)...")
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_clf.fit(X_train_scaled, y_train)
    rf_acc = accuracy_score(y_test, rf_clf.predict(X_test_scaled))
    print(f"Random Forest Accuracy: {rf_acc * 100:.2f}%")
    joblib.dump({'model': rf_clf, 'accuracy': rf_acc}, "rf_model.pkl")
    
    # --- Model 2: Support Vector Machine (Shraddha) ---
    print("\nTraining Support Vector Machine (Shraddha's Model)...")
    svm_clf = SVC(probability=True, random_state=42)
    svm_clf.fit(X_train_scaled, y_train)
    svm_acc = accuracy_score(y_test, svm_clf.predict(X_test_scaled))
    print(f"SVM Accuracy: {svm_acc * 100:.2f}%")
    joblib.dump({'model': svm_clf, 'accuracy': svm_acc}, "svm_model.pkl")
    
    # --- Model 3: Gradient Boosting (Rumana) ---
    print("\nTraining Gradient Boosting Classifier (Rumana's Model)...")
    gb_clf = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gb_clf.fit(X_train_scaled, y_train)
    gb_acc = accuracy_score(y_test, gb_clf.predict(X_test_scaled))
    print(f"Gradient Boosting Accuracy: {gb_acc * 100:.2f}%")
    joblib.dump({'model': gb_clf, 'accuracy': gb_acc}, "gb_model.pkl")
    
    print("\nAll models trained and saved successfully!")

if __name__ == "__main__":
    train_and_save_model()
