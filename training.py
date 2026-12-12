import os
import numpy as np
import tensorflow as tf
from keras import layers, models, optimizers
from sklearn.metrics import matthews_corrcoef, classification_report
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

# DATA LOADING 
def get_dataset(path, img_size=(224, 224), batch_size=32):
    ds = tf.keras.utils.image_dataset_from_directory(
        path,
        image_size=img_size,
        batch_size=batch_size,
        label_mode='int',
        shuffle=True,
        seed=42
    )
    return ds.map(lambda x, y: (x / 255.0, y)).prefetch(tf.data.AUTOTUNE)

train_ds = get_dataset(r'C:\Users\HP\Desktop\TB-Detection-2\dataset\train')
val_ds = get_dataset(r'C:\Users\HP\Desktop\TB-Detection-2\dataset\val')
test_ds = get_dataset(r'C:\Users\HP\Desktop\TB-Detection-2\dataset\test')

# BUILDING MODEL 
def build_scnn(input_shape=(224, 224, 3)):
    model = models.Sequential([
        layers.Input(shape=input_shape),

        layers.Conv2D(32, (5, 5), padding='same', activation='relu'),
        layers.MaxPooling2D(pool_size=(3, 3), strides=(1, 1), padding='same'),

        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D(pool_size=(3, 3), strides=(3, 3), padding='same'),

        layers.Conv2D(96, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D(pool_size=(3, 3), strides=(3, 3), padding='same'),

        layers.Conv2D(96, (3, 3), padding='same', activation='relu', name="last_conv_layer"),
        layers.MaxPooling2D(pool_size=(3, 3), strides=(3, 3), padding='same'),

        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),  # reduce overfitting
        layers.Dense(2, activation='softmax')
    ])

    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

scnn_model = build_scnn()

# CALLBACKS
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    'best_tb_model.keras',   
    monitor='val_accuracy',
    save_best_only=True
)

# TRAINING
history = scnn_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=50,
    callbacks=[early_stop, checkpoint]
)

# EVALUATION 
y_true = []
y_pred = []

for x, y in test_ds:
    preds = scnn_model.predict(x)
    y_pred.extend(np.argmax(preds, axis=1))
    y_true.extend(y.numpy())

mcc = matthews_corrcoef(y_true, y_pred)
print(f"\nMCC: {mcc:.4f}")

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=['Normal', 'TB']))

# CONFUSION MATRIX
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal', 'TB'],
            yticklabels=['Normal', 'TB'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()