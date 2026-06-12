import streamlit as st
import tensorflow as tf
import numpy as np
import librosa
from matplotlib import pyplot
import numpy as np
from tensorflow.image import resize

#Function
@st.cache(allow_output_mutation=True)
def load_model():
    model = tf.keras.models.load_model(
    "Trained_model.h5",
    compile=False
    )

    return model


# Load and preprocess audio data
def load_and_preprocess_data(uploaded_file, target_shape=(150, 150)):
    uploaded_file.seek(0)  # move file pointer to beginning

    data = []
    audio_data, sample_rate = librosa.load(uploaded_file, sr=None)
    # Perform preprocessing (e.g., convert to Mel spectrogram and resize)
    # Define the duration of each chunk and overlap
    chunk_duration = 4  # seconds
    overlap_duration = 2  # seconds
                
    # Convert durations to samples
    chunk_samples = chunk_duration * sample_rate
    overlap_samples = overlap_duration * sample_rate
                
    # Calculate the number of chunks
    num_chunks = int(np.ceil((len(audio_data) - chunk_samples) / (chunk_samples - overlap_samples))) + 1
                
    # Iterate over each chunk
    for i in range(num_chunks):
                    # Calculate start and end indices of the chunk
        start = i * (chunk_samples - overlap_samples)
        end = start + chunk_samples
                    
                    # Extract the chunk of audio
        chunk = audio_data[start:end]
                    
                    # Compute the Mel spectrogram for the chunk
        mel_spectrogram = librosa.feature.melspectrogram(y=chunk, sr=sample_rate)
                    
                #mel_spectrogram = librosa.feature.melspectrogram(y=audio_data, sr=sample_rate)
        mel_spectrogram = resize(np.expand_dims(mel_spectrogram, axis=-1), target_shape)
        data.append(mel_spectrogram)
    
    return np.array(data)


#Tensorflow Model Prediction
def model_prediction(X_test):
    model = load_model()
    y_pred = model.predict(X_test)
    predicted_categories = np.argmax(y_pred,axis=1)
    unique_elements, counts = np.unique(predicted_categories, return_counts=True)
    #print(unique_elements, counts)
    max_count = np.max(counts)
    max_elements = unique_elements[counts == max_count]
    return max_elements[0]

st.set_page_config(
    page_title="Music Genre Classifier",
    page_icon="🎵",
    layout="centered"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* ── Hide Streamlit chrome ── */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }

/* ── Global background ── */
.stApp {
    background: linear-gradient(160deg, #fff5f7 0%, #ffe0e6 40%, #fcd5dc 70%, #f9c8d2 100%);
    font-family: 'Inter', sans-serif;
    overflow-x: hidden;
}

/* ── Decorative wave at bottom ── */
.stApp::after {
    content: '';
    position: fixed;
    bottom: 0;
    left: 0;
    width: 100%;
    height: 220px;
    background: linear-gradient(180deg, transparent 0%, rgba(233, 120, 140, 0.12) 50%, rgba(220, 90, 115, 0.18) 100%);
    border-radius: 60% 60% 0 0 / 100% 100% 0 0;
    pointer-events: none;
    z-index: 0;
}

/* ── Floating music notes ── */
@keyframes floatNote1 { 0%{transform:translateY(0) rotate(0deg);opacity:0.35;} 50%{transform:translateY(-30px) rotate(15deg);opacity:0.55;} 100%{transform:translateY(0) rotate(0deg);opacity:0.35;} }
@keyframes floatNote2 { 0%{transform:translateY(0) rotate(0deg);opacity:0.25;} 50%{transform:translateY(-40px) rotate(-20deg);opacity:0.5;} 100%{transform:translateY(0) rotate(0deg);opacity:0.25;} }
@keyframes floatNote3 { 0%{transform:translateY(0) rotate(0deg);opacity:0.3;} 50%{transform:translateY(-25px) rotate(10deg);opacity:0.45;} 100%{transform:translateY(0) rotate(0deg);opacity:0.3;} }

.music-notes-container {
    position: fixed;
    top: 0; left: 0; width: 100%; height: 100%;
    pointer-events: none;
    z-index: 0;
    overflow: hidden;
}
.music-note {
    position: absolute;
    font-size: 58px;
    color: #e8899a;
    opacity: 0.3;
}
.n1  { top: 8%;  left: 3%;   animation: floatNote1 5s ease-in-out infinite; font-size:56px; }
.n2  { top: 20%; left: 7%;   animation: floatNote2 6s ease-in-out infinite 0.5s; font-size:48px; }
.n3  { top: 40%; left: 2%;   animation: floatNote3 7s ease-in-out infinite 1s; }
.n4  { top: 60%; left: 5%;   animation: floatNote1 5.5s ease-in-out infinite 0.3s; font-size:52px; }
.n5  { top: 75%; left: 8%;   animation: floatNote2 6.5s ease-in-out infinite 1.5s; font-size:42px; }
.n6  { top: 5%;  right: 3%;  animation: floatNote3 6s ease-in-out infinite 0.8s; font-size:60px; }
.n7  { top: 18%; right: 6%;  animation: floatNote1 5s ease-in-out infinite 1.2s; font-size:50px; }
.n8  { top: 35%; right: 2%;  animation: floatNote2 7s ease-in-out infinite 0.4s; font-size:64px; }
.n9  { top: 55%; right: 7%;  animation: floatNote3 5.5s ease-in-out infinite 2s; font-size:44px; }
.n10 { top: 72%; right: 4%;  animation: floatNote1 6s ease-in-out infinite 0.9s; font-size:58px; }
.n11 { top: 85%; right: 9%;  animation: floatNote2 5s ease-in-out infinite 1.7s; font-size:38px; }
.n12 { top: 88%; left: 10%;  animation: floatNote3 6.5s ease-in-out infinite 0.6s; font-size:50px; }

/* ── Music icon circle ── */
.icon-circle {
    width: 90px; height: 90px;
    background: linear-gradient(135deg, #fbb6c4 0%, #f7879c 100%);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    margin: 0 auto 18px auto;
    box-shadow: 0 8px 30px rgba(247, 135, 156, 0.35);
}
.icon-circle span { font-size: 42px; }

/* ── Titles ── */
.main-title {
    text-align: center;
    color: #1a1a2e;
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 4px;
    letter-spacing: -0.5px;
}
.sub-title {
    text-align: center;
    color: #1a1a2e;
    font-size: 16px;
    font-weight: 400;
    margin-bottom: 32px;
}

/* ── Upload card ── */
.upload-card {
    background: rgba(255,255,255,0.75);
    backdrop-filter: blur(12px);
    border: 2px dashed #f0a0b0;
    border-radius: 18px;
    padding: 48px 32px 36px;
    text-align: center;
    max-width: 580px;
    margin: 0 auto 20px auto;
    transition: border-color 0.3s, box-shadow 0.3s;
}
.upload-card:hover {
    border-color: #e8738a;
    box-shadow: 0 8px 32px rgba(232, 115, 138, 0.15);
}
.upload-icon {
    font-size: 48px;
    color: #e8738a;
    margin-bottom: 12px;
}
.upload-text {
    font-size: 16px;
    font-weight: 600;
    color: #374151;
    margin-bottom: 4px;
}
.upload-hint {
    font-size: 13px;
    color: #9ca3af;
    margin-bottom: 0;
}
.or-divider {
    display: flex; align-items: center; gap: 14px;
    max-width: 580px; margin: 18px auto;
    color: #9ca3af; font-size: 13px; font-weight: 500;
}
.or-divider::before, .or-divider::after {
    content: ''; flex: 1; height: 1px; background: #e5c8ce;
}

/* ── Style the Streamlit file uploader ── */
[data-testid="stFileUploader"] {
    max-width: 580px;
    margin: 0 auto;
}
[data-testid="stFileUploader"] section {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
}
[data-testid="stFileUploader"] button {
    background: linear-gradient(135deg, #f0768e 0%, #e05a76 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 10px 28px !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    cursor: pointer !important;
    transition: transform 0.2s, box-shadow 0.2s !important;
    box-shadow: 0 4px 16px rgba(224, 90, 118, 0.3) !important;
}
[data-testid="stFileUploader"] button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 24px rgba(224, 90, 118, 0.45) !important;
}
[data-testid="stFileUploader"] label {
    display: none !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #f0768e 0%, #e05a76 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 10px 28px !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    cursor: pointer !important;
    transition: transform 0.2s, box-shadow 0.2s !important;
    box-shadow: 0 4px 16px rgba(224, 90, 118, 0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 24px rgba(224, 90, 118, 0.45) !important;
}

/* ── Info box ── */
[data-testid="stAlert"] {
    background: rgba(255,255,255,0.7) !important;
    backdrop-filter: blur(8px) !important;
    border: 1px solid #f0c0cc !important;
    border-radius: 12px !important;
    color: #5a2d3a !important;
    max-width: 580px;
    margin: 0 auto;
}

/* ── Result card ── */
.result-box {
    background: linear-gradient(135deg, #f7879c 0%, #e05a76 100%);
    padding: 28px 24px;
    border-radius: 16px;
    text-align: center;
    color: white;
    font-size: 18px;
    font-weight: 600;
    max-width: 580px;
    margin: 24px auto 0 auto;
    box-shadow: 0 8px 32px rgba(224, 90, 118, 0.35);
    animation: resultPop 0.5s cubic-bezier(0.34,1.56,0.64,1);
}
.result-box .genre-label {
    font-size: 36px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-top: 6px;
}
@keyframes resultPop {
    0% { transform: scale(0.8); opacity: 0; }
    100% { transform: scale(1); opacity: 1; }
}

/* ── Spinner ── */
.stSpinner > div > div {
    border-top-color: #e05a76 !important;
}

/* ── Audio player ── */
audio {
    max-width: 580px;
    display: block;
    margin: 12px auto;
}

</style>
""", unsafe_allow_html=True)

# ── Floating music notes ──
st.markdown("""
<div class="music-notes-container">
    <div class="music-note n1">♪</div>
    <div class="music-note n2">♫</div>
    <div class="music-note n3">♩</div>
    <div class="music-note n4">♬</div>
    <div class="music-note n5">♪</div>
    <div class="music-note n6">♫</div>
    <div class="music-note n7">♪</div>
    <div class="music-note n8">♩</div>
    <div class="music-note n9">♬</div>
    <div class="music-note n10">♫</div>
    <div class="music-note n11">♪</div>
    <div class="music-note n12">♬</div>
</div>
""", unsafe_allow_html=True)

# ── Header ──
st.markdown("""
<div class="icon-circle"><span>🎵</span></div>
<h1 class="main-title">Music Genre Classifier</h1>
<p class="sub-title">Upload an MP3 or WAV file and let AI identify its genre</p>
""", unsafe_allow_html=True)

# ── Upload area visual ──
st.markdown("""
<div class="upload-card">
    <div class="upload-icon">☁️</div>
    <p class="upload-text">Drag and drop your file here</p>
    <p class="upload-hint">Limit 200MB per file • MP3, WAV</p>
</div>
<div class="or-divider">OR</div>
""", unsafe_allow_html=True)

test_audio = st.file_uploader(
    "Choose a music file",
    type=["mp3", "wav"]
)

if test_audio is not None:

    col1, col2 = st.columns(2)

    with col1:
        play_btn = st.button("▶ Play Audio")

    with col2:
        predict_btn = st.button("🎯 Predict Genre")

    if play_btn:
        st.audio(test_audio)

    if predict_btn:

        with st.spinner("Analyzing audio..."):

            X_test = load_and_preprocess_data(test_audio)

            result_index = model_prediction(X_test)

            genres = [
                'blues',
                'classical',
                'country',
                'disco',
                'hiphop',
                'jazz',
                'metal',
                'pop',
                'reggae',
                'rock'
            ]

            st.balloons()

            st.markdown(
                f"""
                <div class="result-box">
                    ✨ Predicted Genre
                    <div class="genre-label">{genres[result_index].upper()}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

else:
    st.markdown("""
    <div style="
        background: rgba(255,255,255,0.7);
        backdrop-filter: blur(8px);
        border: 1px solid #f0c0cc;
        border-radius: 12px;
        padding: 16px 24px;
        max-width: 580px;
        margin: 16px auto;
        display: flex;
        align-items: center;
        gap: 12px;
        color: #5a2d3a;
        font-size: 15px;
    ">
        <span style="font-size:20px;">ℹ️</span>
        Upload an MP3 or WAV file to begin.
    </div>
    """, unsafe_allow_html=True)
