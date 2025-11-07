import sounddevice as sd
import librosa
import numpy as np
import torch
import torch.nn as nn
import time
import warnings
warnings.filterwarnings("ignore")

# Define model architecture matching the trained model
class AudioEmotionModel(nn.Module):
    def __init__(self):
        super(AudioEmotionModel, self).__init__()
        self.fc1 = nn.Linear(40, 256)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(128, 6)  # 6 output classes

    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)

# Load the trained model
model = AudioEmotionModel()
model.load_state_dict(torch.load("audio_emotion_model.pth", map_location=torch.device('cpu')))
model.eval()

# Define emotion labels (adjust based on your training)
emotion_labels = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'calm']

# Audio configuration
duration = 3  # seconds
sample_rate = 22050

def record_audio():
    print("🎙️ Speak now...")
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
    sd.wait()
    print("✅ Recording complete.")
    return audio.flatten()

def extract_features(audio, sr=22050):
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc_scaled = np.mean(mfcc.T, axis=0)
    return mfcc_scaled

# Inference loop
if __name__ == "__main__":
    while True:
        audio = record_audio()
        features = extract_features(audio)
        features_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            outputs = model(features_tensor)
            predicted_index = torch.argmax(outputs, dim=1).item()
            predicted_emotion = emotion_labels[predicted_index]

        print(f"🧠 Predicted Emotion: {predicted_emotion}")

        again = input("🔁 Try again? (y/n): ").strip().lower()
        if again != 'y':
            break
