import os
import matplotlib.pyplot as plt
import cv2

# Change this path if needed — assumes you have the dataset inside the same folder
base_path = "fer2013/train/happy"
images = os.listdir(base_path)

# Show first 5 images
for i in range(5):
    img_path = os.path.join(base_path, images[i])
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    plt.subplot(1, 5, i+1)
    plt.imshow(img, cmap='gray')
    plt.axis('off')
    plt.title("happy")

plt.tight_layout()
plt.show()