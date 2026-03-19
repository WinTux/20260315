import tensorflow as tf
from tensorflow import keras
import numpy as np

model = keras.models.load_model("model/model.keras")

with open("model/classes.txt") as f:
    class_names = [line.strip() for line in f.readlines()]

def predict_image(img_path):
    img = keras.utils.load_img(img_path, target_size=(224, 224))
    img_array = keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)

    img_array = keras.applications.resnet.preprocess_input(img_array)

    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0])

    class_name = class_names[np.argmax(score)]
    confidence = float(np.max(score)) * 100

    return class_name, confidence