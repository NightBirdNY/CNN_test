

#Gerekli Kütüphaneler
import keras
import numpy as np
import matplotlib.pyplot as plt

#Veri setimizi yükleyelim
fashion_mnist=keras.datasets.fashion_mnist

(train_images,train_labels),(test_images,test_labels)=fashion_mnist.load_data()

train_images.shape

test_images.shape

#Örnek veriler 
for i in range(9):
    plt.subplot(330+1+i)
    plt.imshow(test_images[i],cmap=plt.get_cmap('gray'))
plt.show()

#sınıflarımız
class_name=['tshirt','pantalon','kazak','elbise','ceket','sandalet','gömlek','spor ayakkabı','canta','cizme']

#veri setimi bölme
from sklearn.model_selection import train_test_split
train_images,validation_images,train_labels,validation_labels=train_test_split(train_images,train_labels,train_size=0.8)

#Model oluşturma
from keras.models import Sequential
from keras.layers import Conv2D,Dense,Flatten,Dropout

model=Sequential()
model.add(Conv2D(32,kernel_size=3,activation='relu',input_shape=(28,28,1)))

model.add(Conv2D(64, kernel_size=3, activation='relu'))

model.add(Flatten())

model.add(Dense(50,activation='relu'))

model.add(Dense(10,activation='softmax'))
                
model.summary()

model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])

train_images=train_images.reshape(-1,28,28,1)
validation_images=validation_images.reshape(-1,28,28,1)
test_images=test_images.reshape(-1,28,28,1)

"""
#Özellik ölçeklendirme yapmadan eğitme
model.fit(train_images,train_labels,epochs=3,validation_data=(validation_images,validation_labels))
"""

#Özellik ölçeklendirme
train_images=train_images/255.0
validation_images=validation_images/255.0
test_images=test_images/255.0

#Özellik ölçeklendirme sonrası eğitim
histories1=model.fit(train_images,train_labels,epochs=10,validation_data=(validation_images,validation_labels))

#Modeli test etme
test_loss,test_acc=model.evaluate(test_images,test_labels)

#Doğruluk ve Kayıp Grafiklerini Çizme

#Kayıp Grafiği

plt.subplot(211)
plt.title('Kayıp')
plt.plot(histories1.history['loss'],color='blue', label='egitim')
plt.plot(histories1.history['val_loss'],color='orange',label='doğrulama')
plt.show()

#Doğruluk grafiği

plt.subplot(212)
plt.title('sınıflandırma Doğruluğu')
plt.plot(histories1.history['accuracy'],color='blue', label='eğitim')
plt.plot(histories1.history['val_accuracy'],color='orange',label='doğrulama')
plt.legend()
plt.show()


#Yeni bir fotograf için tahmin üretme

from keras.preprocessing.image import load_img
from keras.preprocessing.image import img_to_array

img=load_img("sample_image.png",color_mode="grayscale",target_size=(28,28))

img=img_to_array(img)

img=img.reshape(1,28,28,1)

img=img.astype('float32')

img=img/255.0

sonuc=np.argmax(model.predict(img),axis=-1)

print("Sonuc: ")
print(sonuc[0])