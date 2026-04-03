import os
import numpy as np
from PIL import Image

IMG_SIZE = 64
DATA_PATH = "dataset"

def load_data():
    images = []
    labels = []
    classes = [cls for cls in os.listdir(DATA_PATH) if not cls.startswith("__")]

    for label, folder in enumerate(classes):
        folder_path = os.path.join(DATA_PATH, folder)

        for file in os.listdir(folder_path):
            try:
                img_path = os.path.join(folder_path, file)
                img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
                img = np.array(img) / 255.0

                images.append(img)
                labels.append(label)
            except:
                continue

    return np.array(images), np.array(labels), classes