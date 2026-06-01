import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2, preprocess_input, decode_predictions)
from tensorflow.keras.preprocessing import image
# DISCLAIMER , some of the comments has been added by Ai as my code didnt have much comments and i told the Ai to explain the code , also remove dead commented code

# point this at any photo and it tells you whats in it. it uses MobileNetV2,
# a model already trained on millions of images (1000 categories), so i dont
# have to train anything myself. this is "transfer learning" basically lol .
# pip install tensorflow pillow numpy

# load the pretrained model once
model = MobileNetV2(weights="imagenet")


def classify(path, top=3):
    # load and resize to what the model expects (224x224)
    img = image.load_img(path, target_size=(224, 224))
    arr = image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)  # scale the pixels the way mobilenet wants

    preds = model.predict(arr)
    # decode_predictions turns the numbers into readable labels
    results = decode_predictions(preds, top=top)[0]
    return results


def main():
    if len(sys.argv) < 2:
        print("usage: python classify.py photo.jpg")
        return

    print("thinking...")
    for _, label, confidence in classify(sys.argv[1]):
        print(f"  {label:<20} {confidence*100:.1f}%")


if __name__ == "__main__":
    main()
