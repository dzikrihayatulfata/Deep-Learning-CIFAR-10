import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from data.load_data import class_names

st.title("Klasifikasi Gambar CIFAR-10")
model = tf.keras.models.load_model('cifar10_model.h5')

uploaded_file = st.file_uploader("Unggah gambar", type=["png", "jpg"])
if uploaded_file is not None:
    try:
        # Buka dan ubah ukuran gambar, konversi ke RGB
        image = Image.open(uploaded_file).convert('RGB').resize((32, 32))
        
        # Konversi ke array dan normalisasi
        image = np.array(image).astype('float32') / 255.0
        
        # Tambahkan dimensi batch
        image = np.expand_dims(image, axis=0)  # Menjadi (1, 32, 32, 3)
        
        # Verifikasi bentuk
        if image.shape[1:] != (32, 32, 3):
            st.error(f"Bentuk gambar tidak sesuai: {image.shape[1:]}. Harus (32, 32, 3).")
            st.stop()

        # Lakukan prediksi
        prediction = model.predict(image)
        
        # Tampilkan hasil
        predicted_class = class_names[np.argmax(prediction)]
        st.write(f"Prediksi: {predicted_class}")
        st.image(image[0], caption=f"Prediksi: {predicted_class}", use_column_width=True)
    except Exception as e:
        st.error(f"Terjadi kesalahan: {str(e)}")

# Tambahkan informasi jika belum ada gambar yang diunggah
if uploaded_file is None:
    st.info("Silakan unggah gambar untuk memulai klasifikasi.")