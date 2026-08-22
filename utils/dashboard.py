import streamlit as st
import librosa
import numpy as np
import joblib
import tempfile
import os
import speech_recognition as sr

from datetime import datetime
from io import BytesIO

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)
from reportlab.lib.styles import getSampleStyleSheet


# =========================================================
# MODEL
# =========================================================

MODEL_FILE = "model/voice_detector.pkl"


@st.cache_resource
def load_model():

    return joblib.load(MODEL_FILE)


# =========================================================
# FEATURE EXTRACTION
# =========================================================

def extract_features(file_path):

    audio, sample_rate = librosa.load(
        file_path,
        sr=16000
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
    # CHROMA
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
    # COMBINE
    # -----------------------------------------------------

    features = np.concatenate([
        mfcc_features,
        chroma_features
    ])

    return (
        features,
        audio,
        sample_rate,
        mfcc,
        chroma
    )


# =========================================================
# SPEECH TO TEXT
# =========================================================

def speech_to_text(file_path):

    recognizer = sr.Recognizer()

    try:

        with sr.AudioFile(file_path) as source:

            audio = recognizer.record(
                source
            )

        text = recognizer.recognize_google(
            audio
        )

        return text

    except sr.UnknownValueError:

        return ""

    except sr.RequestError:

        return ""

    except Exception:

        return ""


# =========================================================
# PHISHING KEYWORDS
# =========================================================

PHISHING_KEYWORDS = {

    "OTP": [
        "otp",
        "one time password",
        "verification code",
        "security code"
    ],

    "Password": [
        "password",
        "passcode",
        "login credentials"
    ],

    "Banking": [
        "bank account",
        "bank details",
        "account number",
        "credit card",
        "debit card",
        "card number",
        "cvv"
    ],

    "Payment": [
        "make a payment",
        "send money",
        "transfer money",
        "pay now",
        "payment"
    ],

    "Urgency": [
        "urgent",
        "immediately",
        "act now",
        "right now",
        "account will be blocked",
        "account will be closed"
    ],

    "Personal Information": [
        "date of birth",
        "address",
        "aadhaar",
        "pan card",
        "personal information"
    ]
}


# =========================================================
# PHISHING DETECTION
# =========================================================

def detect_phishing_keywords(text):

    text = text.lower()

    detected = []

    for category, keywords in PHISHING_KEYWORDS.items():

        for keyword in keywords:

            if keyword in text:

                detected.append(
                    (category, keyword)
                )

    return detected


# =========================================================
# RISK CALCULATION
# =========================================================

def calculate_risk(detected_keywords):

    count = len(detected_keywords)

    if count == 0:

        return "🟢 LOW RISK"

    elif count <= 2:

        return "🟡 MEDIUM RISK"

    else:

        return "🔴 HIGH RISK"


# =========================================================
# AUDIO ANALYSIS
# =========================================================

def analyze_audio(audio_file, extension):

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
        # FEATURE EXTRACTION
        # -------------------------------------------------

        (
            features,
            audio,
            sample_rate,
            mfcc,
            chroma
        ) = extract_features(
            temp_path
        )

        # -------------------------------------------------
        # MODEL
        # -------------------------------------------------

        model = load_model()

        features = features.reshape(
            1,
            -1
        )

        # -------------------------------------------------
        # PREDICTION
        # -------------------------------------------------

        prediction = model.predict(
            features
        )[0]

        # -------------------------------------------------
        # PROBABILITY
        # -------------------------------------------------

        probabilities = model.predict_proba(
            features
        )[0]

        real_probability = (
            probabilities[0] * 100
        )

        fake_probability = (
            probabilities[1] * 100
        )

        # -------------------------------------------------
        # TRANSCRIPT
        # -------------------------------------------------

        transcript = speech_to_text(
            temp_path
        )

        # -------------------------------------------------
        # PHISHING
        # -------------------------------------------------

        detected_keywords = (
            detect_phishing_keywords(
                transcript
            )
        )

        risk_level = calculate_risk(
            detected_keywords
        )

        # -------------------------------------------------
        # AUDIO INFORMATION
        # -------------------------------------------------

        duration = (
            len(audio) / sample_rate
        )

        return {

            "prediction":
                prediction,

            "real_probability":
                real_probability,

            "fake_probability":
                fake_probability,

            "transcript":
                transcript,

            "detected_keywords":
                detected_keywords,

            "risk_level":
                risk_level,

            "audio":
                audio,

            "sample_rate":
                sample_rate,

            "duration":
                duration,

            "mfcc":
                mfcc,

            "chroma":
                chroma
        }

    except Exception as e:

        st.error(
            f"❌ Error analyzing audio: {e}"
        )

        return None

    finally:

        if os.path.exists(temp_path):

            os.remove(temp_path)


# =========================================================
# PDF REPORT GENERATOR
# =========================================================

def generate_pdf_report(
    result,
    username
):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = styles["Title"]

    heading_style = styles["Heading2"]

    normal_style = styles["BodyText"]

    elements = []

    # -----------------------------------------------------
    # TITLE
    # -----------------------------------------------------

    elements.append(
        Paragraph(
            "VoiceShield - Call Analysis Report",
            title_style
        )
    )

    elements.append(
        Spacer(1, 20)
    )

    # -----------------------------------------------------
    # REPORT INFORMATION
    # -----------------------------------------------------

    elements.append(
        Paragraph(
            "Report Information",
            heading_style
        )
    )

    current_time = datetime.now().strftime(
        "%d-%m-%Y %H:%M:%S"
    )

    elements.append(
        Paragraph(
            f"Username: {username}",
            normal_style
        )
    )

    elements.append(
        Paragraph(
            f"Analysis Date & Time: {current_time}",
            normal_style
        )
    )

    elements.append(
        Spacer(1, 15)
    )

    # -----------------------------------------------------
    # VOICE DETECTION
    # -----------------------------------------------------

    elements.append(
        Paragraph(
            "Voice Detection",
            heading_style
        )
    )

    prediction = result["prediction"]

    if prediction == 0:

        voice_result = (
            "REAL HUMAN VOICE"
        )

        confidence = result[
            "real_probability"
        ]

    else:

        voice_result = (
            "AI-GENERATED / SYNTHETIC VOICE"
        )

        confidence = result[
            "fake_probability"
        ]

    elements.append(
        Paragraph(
            f"Result: {voice_result}",
            normal_style
        )
    )

    elements.append(
        Paragraph(
            f"Confidence: {confidence:.2f}%",
            normal_style
        )
    )

    elements.append(
        Spacer(1, 15)
    )

    # -----------------------------------------------------
    # TRANSCRIPT
    # -----------------------------------------------------

    elements.append(
        Paragraph(
            "Speech Transcript",
            heading_style
        )
    )

    transcript = result[
        "transcript"
    ]

    if transcript:

        elements.append(
            Paragraph(
                transcript,
                normal_style
            )
        )

    else:

        elements.append(
            Paragraph(
                "No speech transcript detected.",
                normal_style
            )
        )

    elements.append(
        Spacer(1, 15)
    )

    # -----------------------------------------------------
    # PHISHING ANALYSIS
    # -----------------------------------------------------

    elements.append(
        Paragraph(
            "Phishing Analysis",
            heading_style
        )
    )

    risk_level = result[
        "risk_level"
    ]

    elements.append(
        Paragraph(
            f"Risk Level: {risk_level}",
            normal_style
        )
    )

    detected_keywords = result[
        "detected_keywords"
    ]

    if detected_keywords:

        elements.append(
            Paragraph(
                "Detected Keywords:",
                normal_style
            )
        )

        for category, keyword in detected_keywords:

            elements.append(
                Paragraph(
                    f"- {category}: {keyword}",
                    normal_style
                )
            )

    else:

        elements.append(
            Paragraph(
                "No predefined phishing keywords detected.",
                normal_style
            )
        )

    elements.append(
        Spacer(1, 15)
    )

    # -----------------------------------------------------
    # AUDIO INFORMATION
    # -----------------------------------------------------

    elements.append(
        Paragraph(
            "Audio Information",
            heading_style
        )
    )

    duration = result[
        "duration"
    ]

    sample_rate = result[
        "sample_rate"
    ]

    elements.append(
        Paragraph(
            f"Duration: {duration:.2f} seconds",
            normal_style
        )
    )

    elements.append(
        Paragraph(
            f"Sample Rate: {sample_rate} Hz",
            normal_style
        )
    )

    elements.append(
        Paragraph(
            "MFCC Features: 20",
            normal_style
        )
    )

    elements.append(
        Paragraph(
            "Chroma Features: 12",
            normal_style
        )
    )

    elements.append(
        Paragraph(
            "Total Features: 32",
            normal_style
        )
    )

    elements.append(
        Spacer(1, 20)
    )

    # -----------------------------------------------------
    # DISCLAIMER
    # -----------------------------------------------------

    elements.append(
        Paragraph(
            "VoiceShield is an experimental AI-based "
            "voice analysis system. Results should not "
            "be considered definitive proof of fraud "
            "or synthetic speech.",
            normal_style
        )
    )

    document.build(
        elements
    )

    buffer.seek(0)

    return buffer.getvalue()


# =========================================================
# CALL ANALYSIS REPORT
# =========================================================

def show_call_report(result):

    st.divider()

    st.header(
        "📋 Call Analysis Report"
    )

    # -----------------------------------------------------
    # REPORT INFORMATION
    # -----------------------------------------------------

    st.subheader(
        "📅 Report Information"
    )

    current_time = datetime.now().strftime(
        "%d-%m-%Y %H:%M:%S"
    )

    username = st.session_state.get(
        "username",
        "User"
    )

    st.write(
        f"**Username:** {username}"
    )

    st.write(
        f"**Analysis Date & Time:** {current_time}"
    )

    # -----------------------------------------------------
    # VOICE RESULT
    # -----------------------------------------------------

    st.subheader(
        "🤖 Voice Detection"
    )

    prediction = result[
        "prediction"
    ]

    real_probability = result[
        "real_probability"
    ]

    fake_probability = result[
        "fake_probability"
    ]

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

    # -----------------------------------------------------
    # TRANSCRIPT
    # -----------------------------------------------------

    st.subheader(
        "📝 Speech Transcript"
    )

    transcript = result[
        "transcript"
    ]

    if transcript:

        st.info(
            transcript
        )

    else:

        st.warning(
            "No speech transcript was detected."
        )

    # -----------------------------------------------------
    # PHISHING
    # -----------------------------------------------------

    st.subheader(
        "🚨 Phishing Analysis"
    )

    risk_level = result[
        "risk_level"
    ]

    st.write(
        f"**Risk Level:** {risk_level}"
    )

    detected_keywords = result[
        "detected_keywords"
    ]

    if detected_keywords:

        st.warning(
            "⚠️ Suspicious keywords detected."
        )

        st.write(
            "**Detected Keywords:**"
        )

        for category, keyword in detected_keywords:

            st.write(
                f"• **{category}** → `{keyword}`"
            )

    else:

        st.success(
            "✅ No predefined phishing keywords detected."
        )

    # -----------------------------------------------------
    # AUDIO INFORMATION
    # -----------------------------------------------------

    st.subheader(
        "🎵 Audio Information"
    )

    duration = result[
        "duration"
    ]

    sample_rate = result[
        "sample_rate"
    ]

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Duration",
            f"{duration:.2f} sec"
        )

    with col2:

        st.metric(
            "Sample Rate",
            f"{sample_rate} Hz"
        )

    with col3:

        st.metric(
            "Total Features",
            "32"
        )

    st.write(
        "**MFCC Features:** 20"
    )

    st.write(
        "**Chroma Features:** 12"
    )

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    st.subheader(
        "🔬 Analysis Summary"
    )

    if prediction == 0:

        st.write(
            "The machine learning model classified "
            "the recording as a **REAL HUMAN VOICE**."
        )

    else:

        st.write(
            "The machine learning model classified "
            "the recording as an "
            "**AI-GENERATED / SYNTHETIC VOICE**."
        )

    if detected_keywords:

        st.write(
            "The speech transcript contained "
            "predefined terms associated with "
            "potential phishing activity."
        )

    else:

        st.write(
            "No predefined phishing keywords were "
            "identified in the speech transcript."
        )

    # -----------------------------------------------------
    # PDF
    # -----------------------------------------------------

    st.divider()

    st.subheader(
        "📄 Generate PDF Report"
    )

    pdf_data = generate_pdf_report(
        result,
        username
    )

    st.download_button(
        label="📥 Download PDF Report",
        data=pdf_data,
        file_name=(
            "VoiceShield_Call_Analysis_Report.pdf"
        ),
        mime="application/pdf"
    )

    st.warning(
        "⚠️ VoiceShield is an experimental detection "
        "system. Results should not be treated as "
        "definitive proof of fraud or AI-generated speech."
    )


# =========================================================
# MAIN DASHBOARD
# =========================================================

def show_dashboard():

    st.title(
        "🛡️ VoiceShield"
    )

    st.write(
        "Welcome to the VoiceShield AI Audio "
        "Detection Dashboard!"
    )

    # =====================================================
    # VOICE ANALYSIS
    # =====================================================

    st.subheader(
        "🎙️ Voice Analysis"
    )

    st.info(
        "Upload a voice recording to analyze "
        "whether it is likely to be real or AI-generated."
    )

    uploaded_file = st.file_uploader(
        "🎵 Upload a voice recording",
        type=[
            "wav",
            "mp3",
            "ogg",
            "flac"
        ],
        key="audio_upload"
    )

    if uploaded_file is not None:

        st.success(
            f"Uploaded: {uploaded_file.name}"
        )

        st.audio(
            uploaded_file
        )

        if st.button(
            "🔍 Analyze Uploaded Voice",
            type="primary"
        ):

            with st.spinner(
                "🔬 Analyzing uploaded voice..."
            ):

                extension = os.path.splitext(
                    uploaded_file.name
                )[1]

                result = analyze_audio(
                    uploaded_file,
                    extension
                )

                if result is not None:

                    st.session_state[
                        "call_analysis"
                    ] = result

    # =====================================================
    # MICROPHONE
    # =====================================================

    st.divider()

    st.subheader(
        "🎙️ Real-Time Microphone Analysis"
    )

    st.write(
        "Record your voice using the microphone "
        "and VoiceShield will analyze the recording."
    )

    microphone_audio = st.audio_input(
        "🎙️ Record Voice"
    )

    if microphone_audio is not None:

        st.success(
            "✅ Voice recording captured!"
        )

        st.audio(
            microphone_audio
        )

        if st.button(
            "🔍 Analyze Recorded Voice",
            type="primary"
        ):

            with st.spinner(
                "🔬 Analyzing recorded voice..."
            ):

                result = analyze_audio(
                    microphone_audio,
                    ".wav"
                )

                if result is not None:

                    st.session_state[
                        "call_analysis"
                    ] = result

    # =====================================================
    # SHOW REPORT
    # =====================================================

    if "call_analysis" in st.session_state:

        show_call_report(
            st.session_state[
                "call_analysis"
            ]
        )

    # =====================================================
    # LOGOUT
    # =====================================================

    st.divider()

    if st.button(
        "🚪 Logout"
    ):

        st.session_state.logged_in = False

        st.session_state.username = None

        st.session_state.pop(
            "call_analysis",
            None
        )

        st.rerun()