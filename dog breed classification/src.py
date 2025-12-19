import cv2
import numpy as np
import os

def load_images(folder, img_size=224):
    images = []
    labels = []

    for label in os.listdir(folder):
        path = os.path.join(folder, label)
        for img in os.listdir(path):
            img_path = os.path.join(path, img)
            image = cv2.imread(img_path)
            image = cv2.resize(image, (img_size, img_size))
            image = image / 255.0
            images.append(image)
            labels.append(label)

    return np.array(images), np.array(labels)
