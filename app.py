import streamlit as st
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import joblib
import os
import tempfile


# =========================================================
# CONFIGURATION
# =========================================================

MODEL_FILE = "model/voice_detector.pkl"


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Voice Deepfake Detector",
    page_icon="🎙️",
    layout="wide"
)


# =========================================================
# TITLE
# =========================================================

st.title("🎙️ Real-Time Deepfake / Voice Phishing Detector")

st.write(
    "Analyze a voice recording using machine learning "
    "to determine whether it is likely to be a real human "
    "voice or an AI-generated voice."
)

st.divider()


# =========================================================
# CHECK MODEL
# =========================================================

if not os.path.exists(MODEL_FILE):

    st.error("❌ Trained model not found.")

    st.info("Please train the model first using:")

    st.code("python train.py")

    st.stop()


# =========================================================
# LOAD MODEL
# =========================================================

try:
    model = joblib.load(MODEL_FILE)

except Exception as e:

    st.error("❌ Could not load the trained model.")

    st.write(e)

    st.stop()


# =========================================================
# SESSION STATE
# =========================================================

if "mic_version" not in st.session_state:
    st.session_state.mic_version = 0

if "analysis" not in st.session_state:
    st.session_state.analysis = None


# =========================================================
# FEATURE EXTRACTION
# =========================================================

def extract_features(file_path):

    audio, sample_rate = librosa.load(
        file_path,
        sr=16000,
        mono=True
    )

    # -----------------------------------------------------
    # Check audio volume
    # -----------------------------------------------------

    peak_volume = np.max(np.abs(audio))

    rms_volume = np.sqrt(
        np.mean(audio ** 2)
    )

    # -----------------------------------------------------
    # MFCC
    # -----------------------------------------------------

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=20
    )

    mfcc_features = np.mean(
        mfcc,
        axis=1
    )

    # -----------------------------------------------------
    # Chroma
    # -----------------------------------------------------

    chroma = librosa.feature.chroma_stft(
        y=audio,
        sr=sample_rate
    )

    chroma_features = np.mean(
        chroma,
        axis=1
    )

    # -----------------------------------------------------
    # Combine features
    # -----------------------------------------------------

    features = np.concatenate(
        [
            mfcc_features,
            chroma_features
        ]
    )

    return (
        features,
        audio,
        sample_rate,
        mfcc,
        chroma,
        peak_volume,
        rms_volume
    )


# =========================================================
# ANALYZE AUDIO
# =========================================================

def analyze_audio(audio_file, extension):

    # -----------------------------------------------------
    # Create temporary audio file
    # -----------------------------------------------------

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=extension
    ) as temp_file:

        temp_file.write(
            audio_file.getbuffer()
        )

        temp_path = temp_file.name

    try:

        # -------------------------------------------------
        # Extract features
        # -------------------------------------------------

        (
            features,
            audio,
            sample_rate,
            mfcc,
            chroma,
            peak_volume,
            rms_volume
        ) = extract_features(
            temp_path
        )

        # -------------------------------------------------
        # SILENCE CHECK
        # -------------------------------------------------

        # Very low peak volume means the recording
        # probably contains no usable voice.

        if peak_volume < 0.01:

            st.error(
                "🔇 No audible sound was detected!"
            )

            st.warning(
                "The recording appears to be silent or "
                "extremely quiet. Please check your "
                "microphone and record again."
            )

            return None

        # -------------------------------------------------
        # VERY QUIET AUDIO CHECK
        # -------------------------------------------------

        if rms_volume < 0.003:

            st.warning(
                "⚠️ The recording is extremely quiet. "
                "The prediction may not be reliable."
            )

        # -------------------------------------------------
        # Prepare model input
        # -------------------------------------------------

        features_for_model = features.reshape(
            1,
            -1
        )

        # -------------------------------------------------
        # Prediction
        # -------------------------------------------------

        prediction = model.predict(
            features_for_model
        )[0]

        # -------------------------------------------------
        # Probability
        # -------------------------------------------------

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(
                features_for_model
            )[0]

            real_probability = (
                probabilities[0] * 100
            )

            fake_probability = (
                probabilities[1] * 100
            )

        else:

            # Fallback if model doesn't support
            # probability prediction.

            if prediction == 0:

                real_probability = 100
                fake_probability = 0

            else:

                real_probability = 0
                fake_probability = 100

        return {
            "prediction": prediction,
            "real_probability": real_probability,
            "fake_probability": fake_probability,
            "audio": audio,
            "sample_rate": sample_rate,
            "mfcc": mfcc,
            "chroma": chroma,
            "peak_volume": peak_volume,
            "rms_volume": rms_volume
        }

    except Exception as e:

        st.error(
            "❌ Error while analyzing audio:"
        )

        st.code(str(e))

        return None

    finally:

        if os.path.exists(temp_path):

            os.remove(temp_path)


# =========================================================
# AUDIO SOURCE
# =========================================================

st.subheader("🎤 Choose Audio Source")


tab1, tab2 = st.tabs(
    [
        "📁 Upload Audio",
        "🎙️ Record From Microphone"
    ]
)


# =========================================================
# UPLOAD AUDIO
# =========================================================

with tab1:

    st.write(
        "Upload an existing voice recording."
    )

    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=[
            "wav",
            "mp3",
            "ogg",
            "flac"
        ],
        key="file_upload"
    )

    if uploaded_file is not None:

        st.success(
            f"✅ Audio loaded: {uploaded_file.name}"
        )

        # Play audio
        st.audio(
            uploaded_file
        )

        st.divider()

        if st.button(
            "🔍 Analyze Uploaded Audio",
            type="primary"
        ):

            with st.spinner(
                "🔬 Analyzing uploaded audio..."
            ):

                extension = os.path.splitext(
                    uploaded_file.name
                )[1]

                result = analyze_audio(
                    uploaded_file,
                    extension
                )

                if result is not None:

                    st.session_state.analysis = result


# =========================================================
# MICROPHONE
# =========================================================

with tab2:

    st.write(
        "🎙️ Record a short voice sample using "
        "your computer microphone."
    )

    st.info(
        "Allow microphone permission when your "
        "browser asks for it."
    )

    # -----------------------------------------------------
    # MICROPHONE
    # -----------------------------------------------------

    recorded_audio = st.audio_input(
        "🎙️ Record your voice",
        sample_rate=44100,
        key=f"microphone_{st.session_state.mic_version}"
    )

    if recorded_audio is not None:

        st.success(
            "✅ Voice recording captured!"
        )

        # -------------------------------------------------
        # PLAYBACK
        # -------------------------------------------------

        st.audio(
            recorded_audio
        )

        st.divider()

        # -------------------------------------------------
        # BUTTONS
        # -------------------------------------------------

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                "⬇️ Download Recording",
                data=recorded_audio.getvalue(),
                file_name="microphone_recording.wav",
                mime="audio/wav"
            )

        with col2:

            if st.button(
                "🗑️ Delete & Record New Audio"
            ):

                st.session_state.analysis = None

                st.session_state.mic_version += 1

                st.rerun()

        st.divider()

        # -------------------------------------------------
        # ANALYZE MICROPHONE AUDIO
        # -------------------------------------------------

        if st.button(
            "🔍 Analyze Recorded Voice",
            type="primary"
        ):

            with st.spinner(
                "🔬 Analyzing recorded voice..."
            ):

                result = analyze_audio(
                    recorded_audio,
                    ".wav"
                )

                if result is not None:

                    st.session_state.analysis = result


# =========================================================
# DISPLAY RESULTS
# =========================================================

if st.session_state.analysis is not None:

    result = st.session_state.analysis

    prediction = result["prediction"]

    real_probability = result[
        "real_probability"
    ]

    fake_probability = result[
        "fake_probability"
    ]

    audio = result["audio"]

    sample_rate = result[
        "sample_rate"
    ]

    mfcc = result["mfcc"]

    chroma = result["chroma"]

    peak_volume = result[
        "peak_volume"
    ]

    rms_volume = result[
        "rms_volume"
    ]


    st.divider()


    # =====================================================
    # DETECTION RESULT
    # =====================================================

    st.header("🔎 Detection Result")


    if prediction == 0:

        st.success(
            "🟢 REAL HUMAN VOICE"
        )

        confidence = real_probability

    else:

        st.error(
            "🔴 AI-GENERATED / SYNTHETIC VOICE"
        )

        confidence = fake_probability


    st.metric(
        "Model Confidence",
        f"{confidence:.2f}%"
    )


    # =====================================================
    # CLASSIFICATION CONFIDENCE
    # =====================================================

    st.subheader(
        "📊 Classification Confidence"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "🟢 Real Voice",
            f"{real_probability:.2f}%"
        )

        st.progress(
            int(real_probability)
        )

    with col2:

        st.metric(
            "🔴 AI Generated",
            f"{fake_probability:.2f}%"
        )

        st.progress(
            int(fake_probability)
        )


    # =====================================================
    # AUDIO INFORMATION
    # =====================================================

    st.subheader(
        "🎵 Audio Information"
    )

    duration = (
        len(audio) / sample_rate
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.write(
            "**Sample Rate**"
        )

        st.write(
            f"{sample_rate} Hz"
        )

    with col2:

        st.write(
            "**Duration**"
        )

        st.write(
            f"{duration:.2f} seconds"
        )

    with col3:

        st.write(
            "**Features**"
        )

        st.write(
            "MFCC + Chroma"
        )


    # =====================================================
    # VOLUME INFORMATION
    # =====================================================

    st.subheader(
        "🔊 Recording Quality"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.write(
            "**Peak Volume**"
        )

        st.write(
            f"{peak_volume:.4f}"
        )

    with col2:

        st.write(
            "**Average Volume (RMS)**"
        )

        st.write(
            f"{rms_volume:.4f}"
        )

    if peak_volume < 0.05:

        st.warning(
            "⚠️ The voice recording is quite quiet. "
            "Move closer to the microphone or increase "
            "the microphone input level."
        )

    else:

        st.success(
            "✅ The recording contains detectable audio."
        )


    # =====================================================
    # MEL SPECTROGRAM
    # =====================================================

    st.subheader(
        "📈 Mel Spectrogram"
    )

    mel_spectrogram = (
        librosa.feature.melspectrogram(
            y=audio,
            sr=sample_rate
        )
    )

    spectrogram_db = (
        librosa.power_to_db(
            mel_spectrogram,
            ref=np.max
        )
    )

    fig1, ax1 = plt.subplots(
        figsize=(12, 4)
    )

    librosa.display.specshow(
        spectrogram_db,
        sr=sample_rate,
        x_axis="time",
        y_axis="mel",
        ax=ax1
    )

    ax1.set_title(
        "Mel Spectrogram"
    )

    ax1.set_xlabel(
        "Time"
    )

    ax1.set_ylabel(
        "Frequency"
    )

    st.pyplot(fig1)

    plt.close(fig1)


    # =====================================================
    # MFCC
    # =====================================================

    st.subheader(
        "🧠 MFCC Analysis"
    )

    fig2, ax2 = plt.subplots(
        figsize=(12, 4)
    )

    librosa.display.specshow(
        mfcc,
        sr=sample_rate,
        x_axis="time",
        ax=ax2
    )

    ax2.set_title(
        "Mel-Frequency Cepstral Coefficients (MFCC)"
    )

    ax2.set_xlabel(
        "Time"
    )

    ax2.set_ylabel(
        "MFCC Coefficient"
    )

    st.pyplot(fig2)

    plt.close(fig2)


    # =====================================================
    # CHROMA
    # =====================================================

    st.subheader(
        "🎼 Chroma Feature Analysis"
    )

    fig3, ax3 = plt.subplots(
        figsize=(12, 4)
    )

    librosa.display.specshow(
        chroma,
        y_axis="chroma",
        x_axis="time",
        ax=ax3
    )

    ax3.set_title(
        "Chroma Features"
    )

    ax3.set_xlabel(
        "Time"
    )

    st.pyplot(fig3)

    plt.close(fig3)


    # =====================================================
    # SUMMARY
    # =====================================================

    st.subheader(
        "🔬 Analysis Summary"
    )

    if prediction == 0:

        st.write(
            "The Random Forest model classified "
            "this recording as a **REAL HUMAN VOICE**."
        )

        st.write(
            f"Real-voice model confidence: "
            f"**{real_probability:.2f}%**"
        )

    else:

        st.write(
            "The Random Forest model classified "
            "this recording as an **AI-GENERATED / "
            "SYNTHETIC VOICE**."
        )

        st.write(
            f"AI-generated model confidence: "
            f"**{fake_probability:.2f}%**"
        )


    # =====================================================
    # IMPORTANT WARNING
    # =====================================================

    st.warning(
        "⚠️ Experimental detector: the confidence score "
        "is the Random Forest model's prediction based "
        "on its training data. It is not definitive proof "
        "that a voice is real or AI-generated."
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Voice Deepfake Detector | "
    "Python + Librosa + Random Forest + Streamlit"
)