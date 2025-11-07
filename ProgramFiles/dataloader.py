import os
from PIL import Image
from torch.utils.data import Dataset

class EmotionDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        self.labels = []
        self.label_map = {
            "angry": 0,
            "disgust": 1,
            "fear": 2,
            "happy": 3,
            "sad": 4,
            "surprise": 5,
            "neutral": 6
        }

        for emotion in os.listdir(root_dir):
            emotion_folder = os.path.join(root_dir, emotion)
            if not os.path.isdir(emotion_folder):
                continue
            for img_file in os.listdir(emotion_folder):
                self.images.append(os.path.join(emotion_folder, img_file))
                self.labels.append(self.label_map[emotion])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert("L")  # grayscale
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label
