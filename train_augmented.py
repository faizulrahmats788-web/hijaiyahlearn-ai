import tensorflow as tf
import numpy as np
from pathlib import Path

# Konfigurasi
DATA_PATH = "datasets/AHCD/data_olahan.npz"
BATCH_SIZE = 32
EPOCHS = 5

print("TensorFlow:", tf.__version__)
print("Memuat dataset AHCD...")

data = np.load(DATA_PATH)

X_train = data["img_tr"].astype("float32")
y_train = data["y_tr"].astype("int32")

X_val = data["img_val"].astype("float32")
y_val = data["y_val"].astype("int32")

print("Training:", X_train.shape)
print("Validasi :", X_val.shape)

# Augmentasi acak saat training saja.
# Gambar asli tidak perlu digandakan atau disimpan.
augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.03),
    tf.keras.layers.RandomTranslation(0.05, 0.05),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomContrast(0.10),
    tf.keras.layers.GaussianNoise(0.03),
], name="random_augmentation")


def train_model(nama, path, output, learning_rate, freeze_backbone=False):
    print("\n" + "=" * 55)
    print("TRAINING:", nama)

    base_model = tf.keras.models.load_model(path, compile=False)

    if freeze_backbone:
        # Backbone MobileNetV2 tetap frozen.
        backbone = base_model.get_layer("mobilenetv2_1.00_96")
        backbone.trainable = False

    training_model = tf.keras.Sequential([
        tf.keras.Input(shape=(32, 32, 1)),
        augmentation,
        base_model
    ], name=nama.replace(" ", "_") + "_augmented")

    training_model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True
        )
    ]

    training_model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    Path("models").mkdir(exist_ok=True)
    training_model.save(output)

    print("\nModel tersimpan:", output)
    print("Evaluasi validasi:")
    loss, accuracy = training_model.evaluate(
        X_val, y_val, verbose=0
    )
    print("Loss     :", loss)
    print("Accuracy :", accuracy)


# Fine-tuning CNN
train_model(
    nama="CNN",
    path="models/custom_cnn_hijaiyah.keras",
    output="models/custom_cnn_augmented.keras",
    learning_rate=0.00001
)

# Fine-tuning classifier MobileNetV2
train_model(
    nama="MobileNetV2",
    path="models/mobilenetv2_terbaik.keras",
    output="models/mobilenetv2_augmented.keras",
    learning_rate=0.0001,
    freeze_backbone=True
)

print("\nSELESAI: Kedua model hasil augmentation sudah disimpan.")
