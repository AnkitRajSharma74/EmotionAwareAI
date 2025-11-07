import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from dataloader import EmotionDataset
from improved_model import ImprovedEmotionCNN  # Use your improved model here

# Load the model
model = ImprovedEmotionCNN()
model.load_state_dict(torch.load("improved_emotion_cnn.pth", map_location=torch.device('cpu')))
model.eval()

# Define transformation (same as during training)
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Prepare test data
test_dataset = EmotionDataset(root_dir="fer2013/test", transform=transform)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# Inference
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

# Classification Report
print("\n📊 Classification Report:")
print(classification_report(all_labels, all_preds, target_names=['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']))

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(10, 6))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral'],
            yticklabels=['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral'], cmap="Blues")
plt.title("Confusion Matrix - ImprovedEmotionCNN")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()
