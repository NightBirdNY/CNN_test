from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
import io
from contextlib import redirect_stdout

# --- 1. AYARLAR VE KLASÖR OLUŞTURMA ---
MODEL_ADI = "model_5"
# Modelimiz artık daha yavaş ama daha doğru öğreneceği için epoch sayısını biraz düşürebiliriz.
EPOCHS = 35
BATCH_SIZE = 64

# Sonuçların kaydedileceği klasörü oluşturma
output_dir = 'results/model_5'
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

# --- YENİLİK 1: VERİ ARTIRMA (DATA AUGMENTATION) KATMANI ---
# Bu katman, eğitim sırasında görüntüleri rastgele döndürür, çevirir ve yakınlaştırır.
# Bu sayede model daha çeşitli veri görmüş olur ve ezberlemesi zorlaşır.
data_augmentation = keras.Sequential([
    keras.layers.RandomFlip("horizontal", input_shape=(28, 28, 1)),
    keras.layers.RandomRotation(0.1),
    keras.layers.RandomZoom(0.1),
])

# --- 3. GÜÇLENDİRİLMİŞ CNN MODELİNİ OLUŞTURMA ---
print("\nOverfitting'e karşı güçlendirilmiş model oluşturuluyor...")

# --- YENİLİK 2: L2 DÜZENLİLEŞTİRMESİ (L2 REGULARIZATION) ---
# kernel_regularizer, katmanın ağırlıklarına bir ceza uygulayarak
# modelin aşırı karmaşık desenler öğrenmesini engeller.
l2_reg = keras.regularizers.l2(1e-4) # 0.0001 değeri iyi bir başlangıçtır.

model = keras.models.Sequential([
    # Modeli veri artırma katmanıyla başlatıyoruz
    data_augmentation,

    keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', kernel_regularizer=l2_reg),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPooling2D((2, 2)),

    keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2_reg),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPooling2D((2, 2)),

    keras.layers.Flatten(),

    # Modeli biraz basitleştirmek için nöron sayısını 128'den 64'e düşürüyoruz.
    keras.layers.Dense(64, activation='relu', kernel_regularizer=l2_reg),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.5), # Dropout hala çok önemli, onu koruyoruz.

    keras.layers.Dense(10, activation='softmax')
])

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

report_path = os.path.join(output_dir, 'model_raporu_v3.txt')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(f"MODEL: {MODEL_ADI}\n")
    f.write("=" * 30 + "\n\n")
    f.write("--- KULLANILAN OVERFITTING ÖNLEME TEKNİKLERİ ---\n")
    f.write("- Data Augmentation (RandomFlip, RandomRotation, RandomZoom)\n")
    f.write("- L2 Regularization (1e-4)\n")
    f.write("- Dropout (0.5)\n")
    f.write("- Batch Normalization\n\n")
    f.write("--- SONUÇLAR ---\n")
    f.write(f"Eğitim Epoch Sayısı: {EPOCHS}\n")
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
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Başarım (Accuracy)')
ax1.legend(loc='lower right')
ax2.plot(history.history['loss'], label='Eğitim Kaybı')
ax2.plot(history.history['val_loss'], label='Doğrulama Kaybı')
ax2.set_title('Model Kaybı Grafiği')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Kayıp (Loss)')
ax2.legend(loc='upper right')
plt.tight_layout()
plot_path = os.path.join(output_dir, 'basarim_kayip_grafikleri_v3.png')
plt.savefig(plot_path)
print(f"Grafikler '{plot_path}' dosyasına kaydedildi.")
plt.show()
