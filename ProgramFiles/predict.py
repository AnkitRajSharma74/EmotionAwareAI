import torch
from torchvision import transforms
from torch.utils.data import DataLoader
from dataloader import EmotionDataset
from emotion_model import EmotionCNN

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Define transforms
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Load the test dataset
test_dataset = EmotionDataset(root_dir="fer2013/test", transform=transform)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# Load the trained model
model = EmotionCNN().to(device)
model.load_state_dict(torch.load("emotion_cnn.pth", map_location=device))
model.eval()

# Inference loop
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"✅ Accuracy on test set: {accuracy:.2f}%")
