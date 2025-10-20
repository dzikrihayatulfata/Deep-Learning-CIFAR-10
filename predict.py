import tensorflow as tf
import numpy as np
from data.load_data import class_names
import tensorflow as tf
model = tf.keras.models.load_model('cifar10_model.h5')
print("Model loaded successfully")

def predict_image(model_path, image):
    model = tf.keras.models.load_model(model_path)
    image = image.astype('float32') / 255.0
    image = np.expand_dims(image, axis=0)  # Tambah dimensi batch
    prediction = model.predict(image)
    predicted_class = class_names[np.argmax(prediction)]
    return predicted_class

# Contoh penggunaan
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
image = x_test[0]  # Ambil gambar uji pertama
predicted_class = predict_image('cifar10_model.h5', image)
print(f"Prediksi: {predicted_class}")
