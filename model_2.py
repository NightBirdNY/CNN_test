import tensorflow as tf
# Artık sadece 'tf' importu yeterli, 'keras' için 'tf.keras' kullanacağız
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
import io  # model.summary() çıktısını yakalamak için eklendi
from contextlib import redirect_stdout  # model.summary() çıktısını yakalamak için eklendi
import datetime

# ==============================================================================
# HİPERPARAMETRELER VE AYARLAR
# ==============================================================================
MODEL_NAME = "model_2"
EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.001
# ==============================================================================

# 1. SONUÇLARIN KAYDEDİLECEĞİ KLASÖRÜ OLUŞTURMA
output_dir = os.path.join('results', MODEL_NAME)
os.makedirs(output_dir, exist_ok=True)
print(f"Modelin sonuçları '{output_dir}' klasörüne kaydedilecek.")

# 2. VERİ SETİNİ YÜKLEME VE HAZIRLAMA
print("\nFashion MNIST veri seti yükleniyor...")
(x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

# Normalizasyon
x_train_full = x_train_full / 255.0
x_test = x_test / 255.0

# Veriyi CNN için yeniden şekillendirme
x_train_full = np.expand_dims(x_train_full, -1)
x_test = np.expand_dims(x_test, -1)
print(f"Veri, CNN için yeniden şekillendirildi. Yeni şekil: {x_train_full.shape}")

# Eğitim ve Doğrulama setlerini ayırma
x_train, x_val, y_train, y_val = train_test_split(
    x_train_full, y_train_full, test_size=0.2, random_state=42
)

# 3. CNN MODELİNİ OLUŞTURMA VE DERLEME
print("\nCNN modeli oluşturuluyor...")
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    # 1. EVRİŞİM BLOĞU
    tf.keras.layers.Conv2D(filters=32, kernel_size=(3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
    # 2. EVRİŞİM BLOĞU
    tf.keras.layers.Conv2D(filters=64, kernel_size=(3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
    # 3. EVRİŞİM BLOĞU
    tf.keras.layers.Conv2D(filters=128, kernel_size=(3, 3), activation='relu'),

    # SINIFLANDIRMA BLOĞU
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(10, activation='softmax')
])

# Modeli Derleme
optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
model.compile(optimizer=optimizer,
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 4. MODELİ EĞİTME
print(f"\n'{MODEL_NAME}' modeli eğitiliyor...")
history = model.fit(x_train, y_train,
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    validation_data=(x_val, y_val))

# 5. MODELİ DEĞERLENDİRME
print("\nModel test verisi ile değerlendiriliyor...")
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=2)
print(f"\nTest Başarımı (Accuracy): {test_accuracy:.4f}")

# 6. MODELİ KAYDETME
model_save_path = os.path.join(output_dir, f'{MODEL_NAME}.keras')
model.save(model_save_path)
print(f"\nEğitilmiş model şuraya kaydedildi: {model_save_path}")

# ==============================================================================
# YENİ BÖLÜM: SONUÇLARI METİN DOSYASINA YAZDIRMA
# ==============================================================================
print("Sonuçlar metin dosyasına yazdırılıyor...")
summary_path = os.path.join(output_dir, f'{MODEL_NAME}_summary.txt')

# model.summary() çıktısını bir metin değişkenine yakalamak için
summary_buffer = io.StringIO()
with redirect_stdout(summary_buffer):
    model.summary()
model_summary_string = summary_buffer.getvalue()

with open(summary_path, 'w', encoding='utf-8') as f:
    f.write("=" * 50 + "\n")
    f.write(f"MODEL ÖZETİ: {MODEL_NAME}\n")
    f.write("=" * 50 + "\n\n")

    f.write("--- HİPERPARAMETRELER ---\n")
    f.write(f"Epoch Sayısı: {EPOCHS}\n")
    f.write(f"Batch Büyüklüğü: {BATCH_SIZE}\n")
    f.write(f"Öğrenme Oranı: {LEARNING_RATE}\n\n")

    f.write("--- MODEL MİMARİSİ ---\n")
    f.write(model_summary_string)
    f.write("\n")

    f.write("--- EĞİTİM SONUÇLARI ---\n")
    # En iyi doğrulama başarımını bulalım
    best_val_accuracy = max(history.history['val_accuracy'])
    f.write(f"En Yüksek Doğrulama Başarımı (val_accuracy): {best_val_accuracy:.4f}\n")
    f.write(f"Son Epoch Eğitim Başarımı (accuracy): {history.history['accuracy'][-1]:.4f}\n\n")

    f.write("--- FİNAL TEST SONUÇLARI ---\n")
    f.write(f"Test Kaybı (loss): {test_loss:.4f}\n")
    f.write(f"Test Başarımı (accuracy): {test_accuracy:.4f}\n\n")

    f.write("=" * 50 + "\n")
    f.write(f"Rapor oluşturulma tarihi: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write("=" * 50 + "\n")

print(f"Özet başarıyla '{summary_path}' dosyasına kaydedildi.")
# ==============================================================================

# 7. GRAFİKLERİ OLUŞTURMA VE KAYDETME
print("Eğitim grafikleri oluşturuluyor ve kaydediliyor...")
plt.figure(figsize=(12, 5))
# ... (Grafik kodunun geri kalanı aynı)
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