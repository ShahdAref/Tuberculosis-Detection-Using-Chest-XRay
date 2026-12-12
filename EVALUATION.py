import numpy as np
import tensorflow as tf
from keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix, matthews_corrcoef
import seaborn as sns
import matplotlib.pyplot as plt

# 1. تحميل النموذج المحفوظ
model = load_model('best_tb_model.keras')

def get_dataset(path, img_size=(224, 224), batch_size=32):
    ds = tf.keras.utils.image_dataset_from_directory(
        path,
        image_size=img_size,
        batch_size=batch_size,
        label_mode='int',
        shuffle=False  # مهم جداً: اجعلها False لترتيب النتائج بشكل صحيح
    )
    return ds.map(lambda x, y: (x / 255.0, y)).prefetch(tf.data.AUTOTUNE)

test_ds = get_dataset(r'C:\Users\HP\Desktop\TB-Detection-2\dataset\test')
# استخراج التوقعات والقيم الحقيقية
y_true = []
y_pred = []
for x, y in test_ds:
    preds = model.predict(x, verbose=0)
    y_pred.extend(np.argmax(preds, axis=1))
    y_true.extend(y.numpy())

# حساب المقاييس
mcc = matthews_corrcoef(y_true, y_pred)
print(f"\nMCC Score: {mcc:.4f}")
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=['Normal', 'TB']))
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal', 'TB'],
            yticklabels=['Normal', 'TB'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix - TB Detection')
plt.show()