import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np


model = load_model("D:/vehichal-project/resnet50_vehicle_model.h5")

class_names = ["car", "truck", "bus", "motorcycle"]


img_path = "D:/vehichal-project/images.jpeg"


img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = tf.keras.applications.resnet50.preprocess_input(img_array)


preds = model.predict(img_array)
predicted_class_index = np.argmax(preds, axis=1)[0]
predicted_class_name = class_names[predicted_class_index]
confidence = preds[0][predicted_class_index]


print(f"Predicted class index: {predicted_class_index}")
print(f"Predicted class name: {predicted_class_name}")
print(f"Confidence: {confidence:.4f}")
