import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
import torch.optim as optim

# Load dataset
df = pd.read_csv("features.csv")

# Split features and labels
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# Encode emotion labels
le = LabelEncoder()
y = le.fit_transform(y)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

# Define the model
class AudioEmotionNet(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(AudioEmotionNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

model = AudioEmotionNet(input_dim=X_train.shape[1], output_dim=len(np.unique(y)))

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
for epoch in range(20):
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    print(f"Epoch [{epoch+1}/20], Loss: {loss.item():.4f}")

# Save the model and label encoder
torch.save(model.state_dict(), "audio_emotion_model.pth")
np.save("label_encoder.npy", le.classes_)
print("✅ Model trained and saved!")
