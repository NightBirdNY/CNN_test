import tensorflow as tf
print("Kullanılabilir GPU Sayısı: ", len(tf.config.list_physical_devices('GPU')))
gpu_list = tf.config.list_physical_devices('GPU')
if gpu_list:
    print("GPU bulundu:")
    for gpu in gpu_list:
        print(gpu)
else:
    print("GPU bulunamadı!")