import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Fashion MNIST veri setini yükle
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

# Sınıf isimlerini tanımlayalım
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# --- DEĞİŞİKLİK BURADA BAŞLIYOR ---

# 1. Test setindeki toplam resim sayısını alıyoruz.
# x_test.shape[0] bize test setindeki örnek (resim) sayısını verir (10000).
test_ornek_sayisi = x_test.shape[0]

# 2. 0 ile toplam resim sayısı arasında rastgele bir tamsayı (indeks) seçiyoruz.
# np.random.randint(0, 10000) bize 0 dahil, 10000 hariç bir sayı verir.
# Bu, 0'dan 9999'a kadar olan geçerli indeks aralığına tam olarak uyar.
rastgele_indeks = np.random.randint(0, test_ornek_sayisi)

# --- DEĞİŞİKLİK BURADA BİTİYOR ---

# Rastgele seçilen indeksteki görüntüyü ve etiketi alıyoruz
ornek_goruntu = x_test[rastgele_indeks]
ornek_etiket_indeksi = y_test[rastgele_indeks]
ornek_etiket_ismi = class_names[ornek_etiket_indeksi]

print(f"Test setindeki toplam resim sayısı: {test_ornek_sayisi}")
print(f"Rastgele seçilen görüntünün indeksi: {rastgele_indeks}")
print(f"Görüntünün etiketi: {ornek_etiket_ismi} ({ornek_etiket_indeksi})")

# Görselleştirme (İsteğe bağlı)
plt.imshow(ornek_goruntu, cmap='gray')
plt.title(f"Etiket: {ornek_etiket_ismi} (Indeks: {rastgele_indeks})")
plt.show()

# NumPy dizisini bir resim dosyası olarak kaydetme
# Dosya adını sabit tutabiliriz, her seferinde üzerine yazacaktır.
kaydedilecek_dosya_adi = 'test_random.png'
im = Image.fromarray(ornek_goruntu)
im.save(kaydedilecek_dosya_adi)

print(f"\n'{kaydedilecek_dosya_adi}' ismiyle yeni bir rastgele görüntü başarıyla kaydedildi.")