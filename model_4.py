import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
import io
from contextlib import redirect_stdout

# --- 1. AYARLAR VE KLASÖR OLUŞTURMA ---
MODEL_ADI = "model_4"
# EarlyStopping olmadığı için, ezberlemeyi önlemek amacıyla makul bir epoch sayısı seçiyoruz.
EPOCHS = 40
BATCH_SIZE = 64

# Sonuçların kaydedileceği klasörü oluşturma
output_dir = 'results/model_4'
os.makedirs(output_dir, exist_ok=True)
print(f"Tüm çıktılar '{output_dir}' klasörüne kaydedilecek.")

# --- 2. VERİ SETİNİ YÜKLEME VE HAZIRLAMA ---
print("\nFashion MNIST veri seti yükleniyor...")
(x_train_full, y_train_full), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

# Piksel değerlerini 0-1 arasına getirme (Normalizasyon)
x_train_full = x_train_full / 255.0
x_test = x_test / 255.0

# Görüntüleri CNN için yeniden şekillendirme (kanal boyutu ekleme)
x_train_full = np.expand_dims(x_train_full, -1)
x_test = np.expand_dims(x_test, -1)

# Eğitim setini, eğitim ve doğrulama (validation) olarak ikiye ayırma
x_train, x_val, y_train, y_val = train_test_split(
    x_train_full, y_train_full, test_size=0.2, random_state=42
)

print(f"Eğitim veri boyutu: {x_train.shape}")
print(f"Doğrulama veri boyutu: {x_val.shape}")
print(f"Test veri boyutu: {x_test.shape}")


# --- 3. EN İYİ CNN MODELİNİ OLUŞTURMA ---
print("\nModel oluşturuluyor...")

model = keras.models.Sequential([
    keras.layers.Input(shape=(28, 28, 1)),
    keras.layers.Conv2D(filters=32, kernel_size=(3, 3), padding='same', activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPooling2D(pool_size=(2, 2)),
    keras.layers.Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPooling2D(pool_size=(2, 2)),
    keras.layers.Conv2D(filters=128, kernel_size=(3, 3), padding='same', activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(10, activation='softmax')
])

# Modeli derleme
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])


# --- 4. MODELİ EĞİTME ---
print(f"\n'{MODEL_ADI}' modeli {EPOCHS} epoch boyunca eğitiliyor...")
history = model.fit(x_train, y_train,
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    validation_data=(x_val, y_val))

# --- 5. MODELİ DEĞERLENDİRME VE SONUÇLARI KAYDETME ---

# a. Eğitim ve Doğrulama Sonuçları (Son Epoch'tan)
print("\nEğitim ve Doğrulama sonuçları alınıyor...")
train_acc = history.history['accuracy'][-1]
val_acc = history.history['val_accuracy'][-1]

# b. Test Sonucu
print("Model test verisi ile değerlendiriliyor...")
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

print("-" * 30)
print(f"Eğitim {EPOCHS} epoch sonunda tamamlandı.")
print(f"Son Eğitim Başarımı (Training Accuracy): {train_acc:.4f}")
print(f"Son Doğrulama Başarımı (Validation Accuracy): {val_acc:.4f}")
print(f"Test Başarımı (Test Accuracy): {test_acc:.4f}")
print("-" * 30)

# c. Model Özeti (model.summary())
summary_buffer = io.StringIO()
with redirect_stdout(summary_buffer):
    model.summary()
model_summary_string = summary_buffer.getvalue()

# Sonuçları dosyaya yazma
report_path = os.path.join(output_dir, 'model_raporu_v2.txt')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(f"MODEL: {MODEL_ADI}\n")
    f.write("=" * 30 + "\n\n")
    f.write("--- SONUÇLAR ---\n")
    f.write(f"Eğitim Epoch Sayısı: {EPOCHS}\n")
    f.write(f"Final Eğitim Başarımı (Training Accuracy): {train_acc:.4f}\n")
    f.write(f"Final Doğrulama Başarımı (Validation Accuracy): {val_acc:.4f}\n")
    f.write(f"Test Başarımı (Test Accuracy): {test_acc:.4f}\n\n")
    f.write("--- MODEL MİMARİSİ (model.summary()) ---\n")
    f.write(model_summary_string)

print(f"Başarım değerleri ve model özeti '{report_path}' dosyasına kaydedildi.")

# d. Loss ve Accuracy Grafikleri
print("Loss ve Accuracy grafikleri oluşturulup kaydediliyor...")
plt.style.use('seaborn-v0_8-whitegrid')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Accuracy Grafiği
ax1.plot(history.history['accuracy'], label='Eğitim Başarımı', color='blue')
ax1.plot(history.history['val_accuracy'], label='Doğrulama Başarımı', color='orange')
ax1.set_title(f'{MODEL_ADI} - Model Başarımı Grafiği', fontsize=16)
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Başarım (Accuracy)', fontsize=12)
ax1.legend(loc='lower right')

# Loss Grafiği
ax2.plot(history.history['loss'], label='Eğitim Kaybı', color='blue')
ax2.plot(history.history['val_loss'], label='Doğrulama Kaybı', color='orange')
ax2.set_title(f'{MODEL_ADI} - Model Kaybı Grafiği', fontsize=16)
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Kayıp (Loss)', fontsize=12)
ax2.legend(loc='upper right')

plt.tight_layout()
plot_path = os.path.join(output_dir, 'basarim_kayip_grafikleri_v2.png')
plt.savefig(plot_path)
print(f"Grafikler '{plot_path}' dosyasına kaydedildi.")
plt.show()
