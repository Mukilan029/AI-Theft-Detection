import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns

# --- PATH CONFIGURATION ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CURRENT_DIR)

DATA_PATH = os.path.join(BASE_DIR, 'data_processed')
MODELS_PATH = os.path.join(BASE_DIR, 'models')
MODEL_FILE = os.path.join(MODELS_PATH, 'sentinel_lstm.h5')

def train_model():
    if not os.path.exists(os.path.join(DATA_PATH, 'X.npy')):
        print(f"❌ ERROR: Data not found at {DATA_PATH}")
        return

    print("Loading data...")
    X = np.load(os.path.join(DATA_PATH, 'X.npy'))
    y = np.load(os.path.join(DATA_PATH, 'y.npy'))
    
    y = to_categorical(y).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = Sequential()
    model.add(Input(shape=(30, 132)))
    model.add(LSTM(64, return_sequences=True, activation='relu'))
    model.add(LSTM(128, return_sequences=False, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(2, activation='softmax'))

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

    if not os.path.exists(MODELS_PATH):
        os.makedirs(MODELS_PATH)
        
    checkpoint = ModelCheckpoint(MODEL_FILE, monitor='categorical_accuracy', verbose=1, save_best_only=True, mode='max')
    early_stop = EarlyStopping(monitor='categorical_accuracy', patience=10, restore_best_weights=True)

    print("\n🚀 Training Started...")
    history = model.fit(X_train, y_train, epochs=70, batch_size=32, callbacks=[checkpoint, early_stop], validation_data=(X_test, y_test))

    res = model.predict(X_test)
    ytrue = np.argmax(y_test, axis=1)
    ypred = np.argmax(res, axis=1)

    print("-" * 30)
    print(f"🏆 FINAL ACCURACY: {accuracy_score(ytrue, ypred) * 100:.2f}%")
    print("-" * 30)
    print(f"✅ Model saved to: {MODEL_FILE}")

if __name__ == "__main__":
    train_model()