import tensorflow as tf
from tensorflow import keras
from keras import layers, models
import numpy as np
import matplotlib.pyplot as plt

#loading dataset
(train_images, train_labels), (test_images, test_labels) = keras.datasets.cifar10.load_data()
np.shape(train_images), np.shape(train_labels)

# Normalize pixel values to be between 0 and 1
train_images, test_images = train_images / 255.0, test_images / 255.0

#store class names for dataset
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

#image testing
plt.figure(figsize=(10,10))

for i in range(25):
    plt.subplot(5,5,i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.imshow(train_images[i], cmap = plt.cm.binary)
    plt.xlabel(class_names[train_labels[i][0]])

#Define model ConvNet
model = models.Sequential()
model.add(layers.Conv2D(64, (3, 3), activation = 'relu', input_shape = (32, 32, 3)))
model.add(layers.Conv2D(64, (3, 3), activation = 'relu', input_shape = (30, 30, 64)))
model.add(layers.Conv2D(64, (3, 3), activation = 'relu', input_shape = (28, 28, 64)))
model.add(layers.Conv2D(64, (3, 3), activation = 'relu', input_shape = (26, 26, 64)))
model.add(layers.MaxPooling2D((2, 2)))

model.add(layers.Flatten())
model.add(layers.Dense(64, activation = 'relu'))
model.add(layers.Dense(10, activation = 'softmax'))

#compile model
model.compile(optimizer = 'adam',
              loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits = False),
              metrics = ['accuracy'])
model.summary()

#train model
history = model.fit(train_images, train_labels, epochs = 10,
                    validation_data = (test_images, test_labels))


plt.show()
