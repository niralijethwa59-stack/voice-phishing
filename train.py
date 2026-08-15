import os
import numpy as np
import librosa
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# ==========================================
# DATASET FOLDERS
# ==========================================

REAL_FOLDER = "dataset/real"
FAKE_FOLDER = "dataset/fake"


# ==========================================
# MODEL LOCATION
# ==========================================

MODEL_FOLDER = "model"
MODEL_FILE = os.path.join(
    MODEL_FOLDER,
    "voice_detector.pkl"
)


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(file_path):

    try:

        audio, sample_rate = librosa.load(
            file_path,
            sr=16000
        )

        # -----------------------------
        # MFCC FEATURES
        # -----------------------------

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sample_rate,
            n_mfcc=20
        )

        mfcc_features = np.mean(
            mfcc,
            axis=1
        )


        # -----------------------------
        # CHROMA FEATURES
        # -----------------------------

        chroma = librosa.feature.chroma_stft(
            y=audio,
            sr=sample_rate
        )

        chroma_features = np.mean(
            chroma,
            axis=1
        )


        # -----------------------------
        # COMBINE FEATURES
        # -----------------------------

        features = np.concatenate([
            mfcc_features,
            chroma_features
        ])

        return features


    except Exception as e:

        print(
            f"Error processing {file_path}: {e}"
        )

        return None


# ==========================================
# LOAD DATASET
# ==========================================

def load_dataset():

    X = []
    y = []


    # ======================================
    # REAL VOICES
    # Label = 0
    # ======================================

    print("\nLoading REAL voice files...")

    for filename in os.listdir(REAL_FOLDER):

        if filename.lower().endswith(
            (".wav", ".mp3", ".flac", ".ogg")
        ):

            file_path = os.path.join(
                REAL_FOLDER,
                filename
            )

            print(
                f"Processing REAL: {filename}"
            )

            features = extract_features(
                file_path
            )

            if features is not None:

                X.append(features)

                # 0 = Real voice
                y.append(0)


    # ======================================
    # FAKE / AI VOICES
    # Label = 1
    # ======================================

    print("\nLoading FAKE / AI voice files...")

    for filename in os.listdir(FAKE_FOLDER):

        if filename.lower().endswith(
            (".wav", ".mp3", ".flac", ".ogg")
        ):

            file_path = os.path.join(
                FAKE_FOLDER,
                filename
            )

            print(
                f"Processing FAKE: {filename}"
            )

            features = extract_features(
                file_path
            )

            if features is not None:

                X.append(features)

                # 1 = AI-generated voice
                y.append(1)


    return np.array(X), np.array(y)


# ==========================================
# START TRAINING
# ==========================================

print("\n===================================")
print("VOICE DEEPFAKE DETECTOR")
print("===================================")

print("\nLoading audio dataset...")

X, y = load_dataset()


print("\nTotal samples:", len(X))
print("Real samples:", np.sum(y == 0))
print("Fake samples:", np.sum(y == 1))


# ==========================================
# CHECK DATASET
# ==========================================

if len(X) < 10:

    print("\nERROR:")
    print("Not enough audio samples.")

    print(
        "Please add more audio files "
        "to dataset/real and dataset/fake."
    )

    exit()


if len(np.unique(y)) < 2:

    print("\nERROR:")
    print(
        "Dataset must contain both REAL "
        "and FAKE audio."
    )

    exit()


# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42,

    stratify=y
)


print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# RANDOM FOREST MODEL
# ==========================================

print("\nTraining Random Forest model...")

model = RandomForestClassifier(

    n_estimators=100,

    random_state=42
)


model.fit(
    X_train,
    y_train
)


# ==========================================
# TEST MODEL
# ==========================================

predictions = model.predict(
    X_test
)


accuracy = accuracy_score(
    y_test,
    predictions
)


print("\n===================================")
print(
    "MODEL ACCURACY:",
    round(accuracy * 100, 2),
    "%"
)
print("===================================")


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        predictions,
        target_names=[
            "Real Voice",
            "AI Generated"
        ],
        zero_division=0
    )
)


# ==========================================
# SAVE MODEL
# ==========================================

os.makedirs(
    MODEL_FOLDER,
    exist_ok=True
)


joblib.dump(
    model,
    MODEL_FILE
)


print("\n===================================")
print("MODEL TRAINING COMPLETE!")
print("===================================")

print(
    f"\nModel saved at: {MODEL_FILE}"
)