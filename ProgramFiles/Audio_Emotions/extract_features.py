import os
import librosa
import numpy as np
import pandas as pd

# Path to RAVDESS dataset
DATASET_PATH = r"C:\Users\91702\emotionai-env\ProgramFiles\Audio_Emotions\Ravdess"

# Emotions based on RAVDESS naming convention
EMOTIONS = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

def extract_features(file_path):
    audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast')
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    mfccs_scaled = np.mean(mfccs.T, axis=0)
    return mfccs_scaled

features = []

for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:
        if file.endswith(".wav"):
            print("🔍 Found:", file)  # Debug line
            try:
                emotion_code = file.split("-")[2]
                emotion = EMOTIONS.get(emotion_code)
                if emotion:
                    full_path = os.path.join(root, file)
                    data = extract_features(full_path)
                    features.append([*data, emotion])
            except Exception as e:
                print("⚠️ Error processing file:", file, "→", str(e))

# Save to CSV
df = pd.DataFrame(features)
df.to_csv("features.csv", index=False)
print("✅ Features extracted and saved to features.csv")
