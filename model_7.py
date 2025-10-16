import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
import io
from contextlib import redirect_stdout

# --- 1. AYARLAR VE KLASÖR OLUŞTURMA ---
MODEL_ADI = "model_7"
EPOCHS = 60
BATCH_SIZE = 64

output_dir = 'results/model_7'
os.makedirs(output_dir, exist_ok=True)
print(f"Tüm çıktılar '{output_dir}' klasörüne kaydedilecek.")

# --- 2. VERİ SETİNİ YÜKLEME VE HAZIRLAMA ---
print("\nFashion MNIST veri seti yükleniyor...")
(x_train_full, y_train_full), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

x_train_full = x_train_full / 255.0
x_test = x_test / 255.0

x_train_full = np.expand_dims(x_train_full, -1)
x_test = np.expand_dims(x_test, -1)

x_train, x_val, y_train, y_val = train_test_split(
    x_train_full, y_train_full, test_size=0.2, random_state=42
)

data_augmentation = keras.Sequential([
    keras.layers.RandomFlip("horizontal", input_shape=(28, 28, 1)),
    keras.layers.RandomRotation(0.1),
    keras.layers.RandomZoom(0.1),
])

# --- 3. EN İYİLEŞTİRİLMİŞ CNN MODELİ ---
print("\nİnce ayarlı (fine-tuned) nihai model oluşturuluyor...")
l2_reg = keras.regularizers.l2(1e-5)

model = keras.models.Sequential([
    data_augmentation,

    keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', kernel_regularizer=l2_reg),
    keras.layers.BatchNormalization(),
    keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', kernel_regularizer=l2_reg),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Dropout(0.3),

    keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2_reg),
    keras.layers.BatchNormalization(),
    keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2_reg),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Dropout(0.4),

    # Kapasiteyi bir miktar daha artıralım.
    keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same', kernel_regularizer=l2_reg),
    keras.layers.BatchNormalization(),

    keras.layers.Flatten(),

    # Sınıflandırıcıyı biraz daha güçlendirelim.
    keras.layers.Dense(256, activation='relu', kernel_regularizer=l2_reg),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.5),

    keras.layers.Dense(10, activation='softmax')
])

optimizer = keras.optimizers.Adam(learning_rate=0.001)
model.compile(optimizer=optimizer,
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# --- YENİLİK: DİNAMİK ÖĞRENME ORANI İÇİN CALLBACK ---
# Bu callback, 'val_loss' 3 epoch boyunca iyileşmediğinde
# öğrenme oranını 0.5 ile çarparak düşürür.
learning_rate_reduction = keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    patience=3,
    factor=0.5,
    min_lr=1e-6,
    verbose=1
)

# --- 4. MODELİ EĞİTME ---
print(f"\n'{MODEL_ADI}' modeli {EPOCHS} epoch boyunca eğitiliyor...")
history = model.fit(x_train, y_train,
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    validation_data=(x_val, y_val),
                    callbacks=[learning_rate_reduction]) # Callback'i eğitime dahil ediyoruz.

# --- 5. SONUÇLARI KAYDETME ---
print("\nSonuçlar alınıyor ve kaydediliyor...")
train_acc = history.history['accuracy'][-1]
val_acc = history.history['val_accuracy'][-1]
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

print("-" * 30)
print(f"Eğitim {EPOCHS} epoch sonunda tamamlandı.")
print(f"Son Eğitim Başarımı: {train_acc:.4f}")
print(f"Son Doğrulama Başarımı: {val_acc:.4f}")
print(f"Test Başarımı: {test_acc:.4f}")
print("-" * 30)

summary_buffer = io.StringIO()
with redirect_stdout(summary_buffer):
    model.summary()
model_summary_string = summary_buffer.getvalue()

report_path = os.path.join(output_dir, 'model_7.txt')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(f"MODEL: {MODEL_ADI}\n")
    f.write("=" * 30 + "\n\n")
    f.write("--- KULLANILAN EN İYİLEŞTİRME TEKNİĞİ ---\n")
    f.write("- Dinamik Öğrenme Oranı (ReduceLROnPlateau): Modelin performansı platoya ulaştığında öğrenme oranı otomatik olarak düşürülerek daha hassas öğrenme sağlandı.\n\n")
    f.write("--- SONUÇLAR ---\n")
    f.write(f"Final Eğitim Başarımı: {train_acc:.4f}\n")
    f.write(f"Final Doğrulama Başarımı: {val_acc:.4f}\n")
    f.write(f"Test Başarımı: {test_acc:.4f}\n\n")
    f.write("--- MODEL MİMARİSİ ---\n")
    f.write(model_summary_string)
print(f"Detaylı rapor '{report_path}' dosyasına kaydedildi.")

# Grafikleri çizme
plt.style.use('seaborn-v0_8-whitegrid')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
ax1.plot(history.history['accuracy'], label='Eğitim Başarımı')
ax1.plot(history.history['val_accuracy'], label='Doğrulama Başarımı')
ax1.set_title('Model Başarımı Grafiği')
ax1.legend(loc='lower right')
ax2.plot(history.history['loss'], label='Eğitim Kaybı')
ax2.plot(history.history['val_loss'], label='Doğrulama Kaybı')
ax2.set_title('Model Kaybı Grafiği')
ax2.legend(loc='upper right')
plt.tight_layout()
plot_path = os.path.join(output_dir, 'basarim_kayip_grafikleri_v5_final.png')
plt.savefig(plot_path)
print(f"Grafikler '{plot_path}' dosyasına kaydedildi.")
plt.show()
