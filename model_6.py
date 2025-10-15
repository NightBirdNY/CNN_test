import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
import io
from contextlib import redirect_stdout

# --- 1. AYARLAR VE KLASÖR OLUŞTURMA ---
MODEL_ADI = "model_6"
# Daha karmaşık modelin öğrenmesi için epoch sayısını artırıyoruz.
EPOCHS = 50
BATCH_SIZE = 64

# Sonuçların kaydedileceği klasörü oluşturma
output_dir = 'results/model_6'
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

# Data Augmentation katmanını koruyoruz.
data_augmentation = keras.Sequential([
    keras.layers.RandomFlip("horizontal", input_shape=(28, 28, 1)),
    keras.layers.RandomRotation(0.1),
    keras.layers.RandomZoom(0.1),
])

# --- 3. DENGELENMİŞ CNN MODELİNİ OLUŞTURMA ---
print("\nKapasitesi artırılmış ve dengelenmiş model oluşturuluyor...")

# L2 cezasını biraz azaltarak modele daha fazla esneklik tanıyoruz.
l2_reg = keras.regularizers.l2(1e-5) # 0.00001

model = keras.models.Sequential([
    data_augmentation,

    # 1. EVRİŞİM BLOĞU
    keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', kernel_regularizer=l2_reg),
    keras.layers.BatchNormalization(),

    # 2. EVRİŞİM BLOĞU
    keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', kernel_regularizer=l2_reg),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPooling2D((2, 2)), # 14x14
    keras.layers.Dropout(0.3), # Evrişim katmanlarına da hafif bir dropout ekleyebiliriz.

    # 3. EVRİŞİM BLOĞU
    keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2_reg),
    keras.layers.BatchNormalization(),

    # 4. EVRİŞİM BLOĞU
    keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2_reg),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPooling2D((2, 2)), # 7x7
    keras.layers.Dropout(0.4),

    keras.layers.Flatten(),

    # Sınıflandırıcı katmanını tekrar 128 nörona çıkarıyoruz.
    keras.layers.Dense(128, activation='relu', kernel_regularizer=l2_reg),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.5),

    keras.layers.Dense(10, activation='softmax')
])

# Öğrenme oranını biraz düşürmek de stabiliteyi artırabilir.
optimizer = keras.optimizers.Adam(learning_rate=0.001)

model.compile(optimizer=optimizer,
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# --- 4. MODELİ EĞİTME ---
print(f"\n'{MODEL_ADI}' modeli {EPOCHS} epoch boyunca eğitiliyor...")
history = model.fit(x_train, y_train,
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    validation_data=(x_val, y_val))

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

report_path = os.path.join(output_dir, 'model_raporu_v4.txt')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(f"MODEL: {MODEL_ADI}\n")
    f.write("=" * 30 + "\n\n")
    f.write("--- UYGULANAN DENGELEME STRATEJİSİ ---\n")
    f.write("- Model kapasitesi (derinlik ve nöron sayısı) artırıldı.\n")
    f.write("- L2 Regularization cezası (1e-5) bir miktar gevşetildi.\n")
    f.write("- Data Augmentation ve Dropout gibi güçlü teknikler korundu.\n\n")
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
plot_path = os.path.join(output_dir, 'basarim_kayip_grafikleri_v4.png')
plt.savefig(plot_path)
print(f"Grafikler '{plot_path}' dosyasına kaydedildi.")
plt.show()
