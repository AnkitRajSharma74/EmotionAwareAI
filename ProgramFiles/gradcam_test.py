import torch
import torch.nn.functional as F
from emotion_model import EmotionCNN  # Or ImprovedEmotionCNN
from torchvision import transforms
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Emotion labels
classes = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Load model
model = EmotionCNN()
model.load_state_dict(torch.load("emotion_cnn.pth", map_location=torch.device("cpu")))
model.eval()

# Hook to capture gradients
gradients = []
activations = []

def backward_hook(module, grad_input, grad_output):
    gradients.append(grad_output[0])

def forward_hook(module, input, output):
    activations.append(output)

# Register hooks to last conv layer
target_layer = model.conv2
target_layer.register_forward_hook(forward_hook)
target_layer.register_backward_hook(backward_hook)

# Transform
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Load test image
img_path = "fer2013/test/Happy/ayesha.png"  # Replace with a valid image path from test set
image = Image.open(img_path).convert("RGB")
input_tensor = transform(image).unsqueeze(0)

# Forward + backward pass
output = model(input_tensor)
pred_class = output.argmax().item()

model.zero_grad()
class_loss = output[0, pred_class]
class_loss.backward()

# Grad-CAM calculation
grad = gradients[0].squeeze().detach().numpy()   # [C, H, W]
act = activations[0].squeeze().detach().numpy()  # [C, H, W]

weights = np.mean(grad, axis=(1, 2))  # [C]
cam = np.zeros(act.shape[1:], dtype=np.float32)  # [H, W]

for i, w in enumerate(weights):
    cam += w * act[i]

# Normalize and resize
cam = np.maximum(cam, 0)
cam = cv2.resize(cam, (48, 48))
cam = cam - np.min(cam)
cam = cam / np.max(cam)

# Visualize
img_np = np.array(image.resize((48, 48)))
heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
overlay = cv2.addWeighted(img_np, 0.5, heatmap, 0.5, 0)

plt.title(f"Predicted: {classes[pred_class]}")
plt.imshow(overlay)
plt.axis("off")
plt.show()
