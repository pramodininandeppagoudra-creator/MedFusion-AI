"""
MedFusion AI – Chest X-Ray CNN Training (Lightweight)
Custom compact CNN. For production, use MobileNetV2 + Kaggle dataset.
"""
import os, json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
tf.get_logger().setLevel('ERROR')

IMG_SIZE = 64
BATCH_SIZE = 16
EPOCHS = 8

print("="*55)
print("  MedFusion AI – Chest X-Ray CNN Training")
print("="*55)

# ── Synthetic dataset ────────────────────────────────────────────
print("\n[1/4] Generating training data...")
np.random.seed(42)

def make_xray_like(count, seed=0):
    np.random.seed(seed)
    imgs = np.random.normal(0.25, 0.12, (count, IMG_SIZE, IMG_SIZE, 1)).astype(np.float32).clip(0,1)
    lbls = np.random.randint(0, 2, count).astype(np.float32)
    for i in range(count):
        if lbls[i] == 1:
            for _ in range(np.random.randint(1,4)):
                cx = np.random.randint(10, IMG_SIZE-10)
                cy = np.random.randint(10, IMG_SIZE-10)
                r  = np.random.randint(5, 15)
                imgs[i, max(0,cx-r):cx+r, max(0,cy-r):cy+r, 0] += np.random.uniform(0.2, 0.5)
    imgs = imgs.clip(0,1)
    return np.repeat(imgs, 3, axis=-1), lbls

X_tr, y_tr = make_xray_like(600, seed=1)
X_va, y_va = make_xray_like(150, seed=2)
print(f"      Train: {X_tr.shape}  Val: {X_va.shape}")

# ── Build compact CNN ────────────────────────────────────────────
print("\n[2/4] Building CNN architecture...")
model = keras.Sequential([
    keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2),
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2),
    layers.Conv2D(128, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2),
    layers.Conv2D(128, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(1, activation='sigmoid')
], name='ChestXRay_CNN')

model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss='binary_crossentropy',
    metrics=['accuracy',
             keras.metrics.AUC(name='auc'),
             keras.metrics.Precision(name='precision'),
             keras.metrics.Recall(name='recall')]
)
print(f"      Parameters: {model.count_params():,}")

# ── Train ────────────────────────────────────────────────────────
print("\n[3/4] Training CNN...")
history = model.fit(
    X_tr, y_tr,
    validation_data=(X_va, y_va),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[
        keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=0)
    ],
    verbose=1
)
val_acc = max(history.history['val_accuracy'])
val_auc = max(history.history['val_auc'])
print(f"\n      Best Val Accuracy : {val_acc*100:.1f}%")
print(f"      Best Val AUC      : {val_auc:.4f}")

# ── Save ─────────────────────────────────────────────────────────
print("\n[4/4] Saving model...")
os.makedirs('models', exist_ok=True)
model.save('models/xray_cnn_model.keras')
config = {
    "img_size": IMG_SIZE, "classes": ["Normal","Pneumonia"],
    "threshold": 0.5,
    "val_accuracy": round(float(val_acc), 4),
    "val_auc": round(float(val_auc), 4),
    "architecture": "Custom 4-Block CNN",
    "framework": "TensorFlow/Keras 2.x"
}
with open('models/xray_model_config.json','w') as f:
    json.dump(config, f, indent=2)
print("      Saved → models/xray_cnn_model.keras")
print("      Saved → models/xray_model_config.json")
print(f"\n✓ Done! Val Accuracy: {val_acc*100:.1f}%  AUC: {val_auc:.4f}")
print("\nNOTE: For production use the Kaggle Chest X-Ray dataset:")
print("https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia")
