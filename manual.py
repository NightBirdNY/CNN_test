import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# --- 1. ADIM: Model ve Görüntü Yollarını Belirleme ---
model_yolu = 'results/model_10/model_10.keras'
goruntu_yolu = 'test_random.png' # Az önce kaydettiğimiz dosyanın adı

# --- 2. ADIM: Modeli Yükleme ---
model = tf.keras.models.load_model(model_yolu)
model.summary() # Girdi şeklini (input_shape) kontrol edin! Genelde (None, 28, 28, 1) olmalıdır.

# --- 3. ADIM: Görüntüyü Yükleme ve Ön İşleme ---
# Fashion MNIST 28x28'dir.
img_height = 28
img_width = 28

# Görüntüyü yüklerken siyah-beyaz (grayscale) olduğunu belirtiyoruz.
img = image.load_img(goruntu_yolu, target_size=(img_height, img_width), color_mode="grayscale")

# Görüntüyü numpy dizisine çeviriyoruz. Shape: (28, 28)
img_array = image.img_to_array(img)

# DİKKAT: Model (28, 28, 1) şeklinde girdi bekler, bu yüzden kanal boyutu ekliyoruz.
# Shape: (28, 28) -> (28, 28, 1)
img_array = np.expand_dims(img_array, axis=-1) # Sona bir boyut ekle

# Model batch beklediği için bir de batch boyutu ekliyoruz.
# Shape: (28, 28, 1) -> (1, 28, 28, 1)
img_batch = np.expand_dims(img_array, axis=0)

# NORMALİZASYON: Fashion MNIST'i eğitirken yaptığınız gibi 255'e bölüyoruz.
processed_image = img_batch / 255.0

print(f"\nModele gönderilecek verinin son şekli: {processed_image.shape}")

# --- 4. ADIM: Tahmin Yapma ---
prediction = model.predict(processed_image)

# --- 5. ADIM: Sonucu Yorumlama ---
# Fashion MNIST sınıf isimlerini doğru sırayla yazın
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

predicted_class_index = np.argmax(prediction[0])
predicted_class_name = class_names[predicted_class_index]
confidence = np.max(prediction[0])

print(f"\nTahmin Edilen Sınıf: {predicted_class_name}")
print(f"Eminlik (Confidence): {confidence:.2f}")