import tensorflow as tf
from tensorflow import keras
import numpy as np  # Veri şekillendirme için NumPy'ı ekliyoruz
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split

# ==============================================================================
# HİPERPARAMETRELER VE AYARLAR - İlk CNN Modelimiz
# ==============================================================================
MODEL_NAME = "model_1"
EPOCHS = 15  # CNN'ler genellikle daha az epoch'ta daha iyi öğrenir
BATCH_SIZE = 32
LEARNING_RATE = 0.001
# ==============================================================================

# 1. SONUÇLARIN KAYDEDİLECEĞİ KLASÖRÜ OLUŞTURMA
output_dir = os.path.join('results', MODEL_NAME)
os.makedirs(output_dir, exist_ok=True)
print(f"Modelin sonuçları '{output_dir}' klasörüne kaydedilecek.")

# 2. VERİ SETİNİ YÜKLEME VE HAZIRLAMA
print("\nFashion MNIST veri seti yükleniyor...")
(x_train_full, y_train_full), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

# Normalizasyon
x_train_full = x_train_full / 255.0
x_test = x_test / 255.0

# ==============================================================================
# YENİ VE ÖNEMLİ ADIM: VERİYİ CNN İÇİN YENİDEN ŞEKİLLENDİRME
# ------------------------------------------------------------------------------
# (num_samples, 28, 28) -> (num_samples, 28, 28, 1)
# Sona eklediğimiz '1', resimlerin siyah-beyaz (tek kanallı) olduğunu belirtir.
x_train_full = np.expand_dims(x_train_full, -1)
x_test = np.expand_dims(x_test, -1)
print(f"Veri, CNN için yeniden şekillendirildi. Yeni şekil: {x_train_full.shape}")
# ==============================================================================

# Eğitim ve Doğrulama setlerini ayırma
x_train, x_val, y_train, y_val = train_test_split(
    x_train_full, y_train_full, test_size=0.2, random_state=42
)

# 3. CNN MODELİNİ OLUŞTURMA VE DERLEME
print("\nCNN modeli oluşturuluyor...")
model = keras.Sequential([
    # Input shape'i (28, 28, 1) olarak güncelliyoruz
    keras.layers.Input(shape=(28, 28, 1)),

    # 1. EVRİŞİM BLOĞU
    # 32 adet 3x3'lük filtre ile resimdeki temel özellikleri (kenarlar vb.) arar
    keras.layers.Conv2D(filters=32, kernel_size=(3, 3), activation='relu'),
    # Bulunan özelliklerin en belirgin olanlarını alarak haritayı 2x2 küçültür
    keras.layers.MaxPooling2D(pool_size=(2, 2)),

    # 2. EVRİŞİM BLOĞU
    # 64 adet filtre ile ilk blokta bulunan basit özelliklerden daha karmaşık desenler arar
    keras.layers.Conv2D(filters=64, kernel_size=(3, 3), activation='relu'),
    keras.layers.MaxPooling2D(pool_size=(2, 2)),

    # SINIFLANDIRMA BLOĞU
    # Elde edilen 2D özellik haritalarını tek boyutlu bir vektöre düzleştirir
    keras.layers.Flatten(),
    # Sınıflandırma için tam bağlantılı katman
    keras.layers.Dense(64, activation='relu'),
    # Overfitting'i önlemek için Dropout
    keras.layers.Dropout(0.5),
    # 10 sınıf için çıkış katmanı
    keras.layers.Dense(10, activation='softmax')
])

# Modeli Derleme
optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)
model.compile(optimizer=optimizer,
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.summary()

# 4. MODELİ EĞİTME ve GERİ KALAN ADIMLAR... (Tamamen aynı)
print(f"\n'{MODEL_NAME}' modeli eğitiliyor...")
history = model.fit(x_train, y_train,
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    validation_data=(x_val, y_val))

print("\nModel test verisi ile değerlendiriliyor...")
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=2)
print(f"\nTest Başarımı (Accuracy): {test_accuracy:.4f}")
model_save_path = os.path.join(output_dir, f'{MODEL_NAME}.keras')
model.save(model_save_path)
print(f"\nEğitilmiş model şuraya kaydedildi: {model_save_path}")
print("Eğitim grafikleri oluşturuluyor ve kaydediliyor...")
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Eğitim Başarımı')
plt.plot(history.history['val_accuracy'], label='Doğrulama Başarımı')
plt.title(f'{MODEL_NAME} - Model Başarımı')
plt.ylabel('Başarım (Accuracy)')
plt.xlabel('Epoch')
plt.legend(loc='lower right')
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Eğitim Kaybı')
plt.plot(history.history['val_loss'], label='Doğrulama Kaybı')
plt.title(f'{MODEL_NAME} - Model Kaybı')
plt.ylabel('Kayıp (Loss)')
plt.xlabel('Epoch')
plt.legend(loc='upper right')
plt.tight_layout()
plot_save_path = os.path.join(output_dir, f'{MODEL_NAME}_plots.png')
plt.savefig(plot_save_path)
print(f"Grafikler şuraya kaydedildi: {plot_save_path}")
plt.show()