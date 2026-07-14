import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

(X_train, y_train), (X_test, y_test) = mnist.load_data()
print("Training Images :", X_train.shape)
print("Training Labels :", y_train.shape)
print("Testing Images  :", X_test.shape)
print("Testing Labels  :", y_test.shape)

X_train = X_train.astype("float32").reshape(-1, 28, 28, 1) / 255.0
X_test = X_test.astype("float32").reshape(-1, 28, 28, 1) / 255.0

# Clean, non-augmented validation split (keeps EarlyStopping/Checkpoint signal honest)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=SEED, stratify=y_train
)

# Mild augmentation -> generalizes to hand-drawn digits without distorting identity
datagen = ImageDataGenerator(
    rotation_range=10, width_shift_range=0.10,
    height_shift_range=0.10, zoom_range=0.10, shear_range=8
)
datagen.fit(X_tr)

model = Sequential([
    Conv2D(32, (3, 3), padding="same", activation="relu", input_shape=(28, 28, 1)),
    BatchNormalization(),
    Conv2D(32, (3, 3), padding="same", activation="relu"),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.25),

    Conv2D(64, (3, 3), padding="same", activation="relu"),
    BatchNormalization(),
    Conv2D(64, (3, 3), padding="same", activation="relu"),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.25),

    Flatten(),
    Dense(256, activation="relu"),
    BatchNormalization(),
    Dropout(0.5),
    Dense(10, activation="softmax"),
])
model.summary()

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

callbacks = [
    EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True, verbose=1),
    ModelCheckpoint("bestmodel.h5", monitor="val_accuracy", save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
]

history = model.fit(
    datagen.flow(X_tr, y_tr, batch_size=128, seed=SEED),
    validation_data=(X_val, y_val),
    epochs=10,
    callbacks=callbacks,
)

loss, accuracy = model.evaluate(X_test, y_test)
print("\nTest Accuracy :", accuracy * 100)

model.save("bestmodel.h5")
print("\nModel saved successfully as bestmodel.h5")

for key_pair, title, ylabel in [
    (("accuracy", "val_accuracy"), "Model Accuracy", "Accuracy"),
    (("loss", "val_loss"), "Model Loss", "Loss"),
]:
    plt.figure(figsize=(8, 5))
    plt.plot(history.history[key_pair[0]], label=f"Training {ylabel}")
    plt.plot(history.history[key_pair[1]], label=f"Validation {ylabel}")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()

# Optional diagnostic: which digits get confused with which
try:
    from sklearn.metrics import confusion_matrix
    import seaborn as sns

    y_pred = np.argmax(model.predict(X_test), axis=1)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.show()
except ImportError:
    print("seaborn not installed - skipping confusion matrix plot.")