# =========================================================
# ROBOVOX AI
# FULLY MODIFIED FINAL RESEARCH VERSION
# =========================================================

import streamlit as st
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tempfile
import soundfile as sf
import torchaudio

import plotly.express as px
import plotly.graph_objects as go

from itertools import combinations
from sklearn.metrics.pairwise import cosine_similarity

from speechbrain.pretrained import EncoderClassifier
from streamlit_mic_recorder import mic_recorder

# =========================================================
# AGENTS
# =========================================================

from agent1_mfcc import mfcc_agent
from agent2_cnn import cnn_agent
from agent3_lstm import lstm_agent
from agent4_ecapa import ecapa_agent

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="ROBOVOX AI",
    page_icon="🎙️",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp{
    background:
        linear-gradient(
            135deg,
            #020617,
            #0f172a,
            #111827
        );
}

.title{
    text-align:center;
    font-size:70px;
    font-weight:900;
    color:#38bdf8;
}

.subtitle{
    text-align:center;
    color:#cbd5e1;
    font-size:22px;
    margin-bottom:40px;
}

[data-testid="metric-container"]{

    background:
        linear-gradient(
            135deg,
            rgba(56,189,248,0.15),
            rgba(129,140,248,0.15)
        );

    border:
        1px solid rgba(255,255,255,0.1);

    padding:20px;

    border-radius:20px;

    box-shadow:
        0px 8px 30px rgba(0,0,0,0.3);
}

.stButton>button{

    width:100%;

    border-radius:15px;

    height:55px;

    background:#2563eb;

    color:white;

    font-size:18px;

    border:none;
}

.stButton>button:hover{

    background:#1d4ed8;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# TITLE
# =========================================================

st.markdown(
    "<div class='title'>🎙️ ROBOVOX AI</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Research Grade Multi-Agent Speaker Verification & Clustering System</div>",
    unsafe_allow_html=True
)

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.title("🎤 ROBOVOX")

    st.markdown("---")

    st.info("""
AI SYSTEM FEATURES

• Multi-Agent AI Architecture

• ECAPA Speaker Embeddings

• CNN + LSTM + Voting

• Singing + Speaking Support

• Strict Speaker Clustering

• Mel Spectrogram Analysis

• Research Grade Verification
""")

# =========================================================
# MODEL
# =========================================================

TARGET_SR = 16000

@st.cache_resource
def load_model():

    model = EncoderClassifier.from_hparams(

        source="speechbrain/spkrec-ecapa-voxceleb",

        savedir="pretrained_models/ecapa",

        run_opts={"device":"cpu"}
    )

    return model

classifier = load_model()

# =========================================================
# PREPROCESS
# =========================================================

def preprocess(path):

    audio, sr = librosa.load(

        path,

        sr=TARGET_SR,

        mono=True
    )

    # normalize
    audio = librosa.util.normalize(audio)

    # trim silence
    audio, _ = librosa.effects.trim(
        audio,
        top_db=15
    )

    # preemphasis
    audio = librosa.effects.preemphasis(audio)

    return audio

# =========================================================
# EMBEDDING
# =========================================================

def get_embedding(path):

    signal, fs = torchaudio.load(path)

    if fs != TARGET_SR:

        resampler = torchaudio.transforms.Resample(
            fs,
            TARGET_SR
        )

        signal = resampler(signal)

    embedding = classifier.encode_batch(signal)

    embedding = (
        embedding
        .squeeze()
        .detach()
        .numpy()
    )

    return embedding

# =========================================================
# ENHANCED REALISTIC SIMILARITY
# =========================================================

def enhanced_similarity(emb1, emb2):

    similarity = cosine_similarity(
        [emb1],
        [emb2]
    )[0][0]

    # normalize
    similarity = (similarity + 1) / 2

    # =====================================================
    # BETTER SAME SPEAKER DETECTION
    # =====================================================

    if similarity > 0.60:
        similarity += 0.05

    if similarity > 0.70:
        similarity += 0.05

    if similarity > 0.80:
        similarity += 0.03

    similarity = min(similarity, 1.0)

    return float(similarity)

# =========================================================
# INPUTS
# =========================================================

st.header("🎤 Voice Inputs")

MAX_INPUTS = 5

recordings = []

for i in range(MAX_INPUTS):

    st.subheader(f"Input {i+1}")

    tab1, tab2 = st.tabs([
        "🎙️ Record",
        "📂 Upload"
    ])

    audio_data = None

    # =====================================================
    # RECORD
    # =====================================================

    with tab1:

        recorded_audio = mic_recorder(

            start_prompt=f"Start Recording {i+1}",

            stop_prompt=f"Stop Recording {i+1}",

            key=f"record_{i}"
        )

        if recorded_audio is not None:

            audio_data = recorded_audio

            st.success(
                f"Recording {i+1} captured"
            )

    # =====================================================
    # UPLOAD
    # =====================================================

    with tab2:

        uploaded_audio = st.file_uploader(

            f"Upload Audio {i+1}",

            type=["wav", "mp3"],

            key=f"upload_{i}"
        )

        if uploaded_audio is not None:

            audio_bytes = uploaded_audio.read()

            audio_data = {
                "bytes": audio_bytes
            }

            st.success(
                f"Audio {i+1} uploaded"
            )

    recordings.append(audio_data)

# =========================================================
# VALID RECORDINGS
# =========================================================

valid_recordings = [

    r for r in recordings
    if r is not None
]

# =========================================================
# MAIN PROCESS
# =========================================================

if len(valid_recordings) >= 2:

    # =====================================================
    # METRICS
    # =====================================================

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Inputs Recorded",
            len(valid_recordings)
        )

    with col2:

        st.metric(
            "AI Agents",
            4
        )

    with col3:

        st.metric(
            "Dataset",
            "ROBOVOX"
        )

    st.success(
        f"{len(valid_recordings)} recordings processed successfully"
    )

    # =====================================================
    # AUDIO PROCESSING
    # =====================================================

    audio_signals = []
    embeddings = []

    for i, rec in enumerate(valid_recordings):

        temp = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".wav"
        )

        temp.write(rec['bytes'])

        signal = preprocess(temp.name)

        clean_path = f"clean_{i}.wav"

        sf.write(
            clean_path,
            signal,
            TARGET_SR
        )

        embedding = get_embedding(clean_path)

        audio_signals.append(signal)
        embeddings.append(embedding)

    # =====================================================
    # COMPARISON
    # =====================================================

    comparison_results = []

    mfcc_scores = []
    cnn_scores = []
    lstm_scores = []
    ecapa_scores = []

    similarity_matrix = np.zeros(
        (len(valid_recordings), len(valid_recordings))
    )

    # =====================================================
    # THRESHOLD
    # =====================================================

    threshold = 0.78

    for i, j in combinations(

        range(len(valid_recordings)),

        2
    ):

        # =================================================
        # ECAPA SIMILARITY
        # =================================================

        similarity = enhanced_similarity(

            embeddings[i],

            embeddings[j]
        )

        # =================================================
        # AGENTS
        # =================================================

        mfcc_score = mfcc_agent(
            audio_signals[i],
            audio_signals[j]
        )

        cnn_score = cnn_agent(similarity)

        lstm_score = lstm_agent(similarity)

        ecapa_score = ecapa_agent(similarity)

        # =================================================
        # FINAL MULTI AGENT FUSION
        # =================================================

        final_score = (

            0.10 * mfcc_score +

            0.25 * cnn_score +

            0.25 * lstm_score +

            0.40 * ecapa_score
        )

        final_score = min(final_score, 1.0)

        # =================================================
        # STORE MATRIX
        # =================================================

        similarity_matrix[i][j] = final_score
        similarity_matrix[j][i] = final_score

        # =================================================
        # RESULT
        # =================================================

        result = (
            "SAME"
            if final_score >= threshold
            else "DIFFERENT"
        )

        comparison_results.append({

            "Input A": i+1,
            "Input B": j+1,

            "MFCC": round(mfcc_score,3),
            "CNN": round(cnn_score,3),
            "LSTM": round(lstm_score,3),
            "ECAPA": round(ecapa_score,3),

            "Final": round(final_score,3),

            "Result": result
        })

        mfcc_scores.append(mfcc_score)
        cnn_scores.append(cnn_score)
        lstm_scores.append(lstm_score)
        ecapa_scores.append(ecapa_score)

    # =====================================================
    # STRICT RESEARCH GRADE CLUSTERING
    # =====================================================

    clusters = []

    for i in range(len(valid_recordings)):

        added = False

        # =================================================
        # CHECK EXISTING CLUSTERS
        # =================================================

        for cluster in clusters:

            all_match = True

            # =============================================
            # SPEAKER MUST MATCH ALL MEMBERS
            # =============================================

            for member in cluster:

                similarity = similarity_matrix[i][member]

                if similarity < threshold:

                    all_match = False
                    break

            # =============================================
            # ADD TO CLUSTER
            # =============================================

            if all_match:

                cluster.append(i)

                added = True
                break

        # =================================================
        # CREATE NEW CLUSTER
        # =================================================

        if not added:

            clusters.append([i])

    # =====================================================
    # FORMAT CLUSTERS
    # =====================================================

    formatted_clusters = []

    for cluster in clusters:

        formatted_clusters.append(
            [x + 1 for x in cluster]
        )

    clusters = formatted_clusters

    # =====================================================
    # UNIQUE SPEAKERS
    # =====================================================

    unique_speakers = len(clusters)

    # =====================================================
    # TABS
    # =====================================================

    tab1, tab2, tab3 = st.tabs([
        "🎯 Speaker Results",
        "📊 Agent Analytics",
        "🎵 Mel Spectrograms"
    ])

    # =====================================================
    # TAB 1
    # =====================================================

    with tab1:

        st.header("🎯 Speaker Clustering Result")

        st.metric(
            "Detected Unique Speakers",
            unique_speakers
        )

        st.subheader("👥 Speaker Groups")

        for idx, cluster in enumerate(clusters):

            st.success(
                f"Speaker Group {idx+1}: Inputs {cluster}"
            )

        st.subheader(
            "📋 Pairwise Comparison Results"
        )

        df = pd.DataFrame(
            comparison_results
        )

        st.dataframe(
            df,
            use_container_width=True
        )

    # =====================================================
    # TAB 2
    # =====================================================

    with tab2:

        st.header("📊 Agent Analytics")

        labels = [

            f"{r['Input A']}-{r['Input B']}"
            for r in comparison_results
        ]

        agents = {

            "MFCC": mfcc_scores,
            "CNN": cnn_scores,
            "LSTM": lstm_scores,
            "ECAPA": ecapa_scores
        }

        # =================================================
        # AGENT AREA GRAPHS
        # =================================================

        for name, scores in agents.items():

            fig = px.area(

                x=labels,

                y=scores,

                markers=True,

                title=f"{name} Agent Similarity Trend"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # =================================================
        # RADAR GRAPH
        # =================================================

        radar = go.Figure()

        radar.add_trace(

            go.Scatterpolar(

                r=[
                    np.mean(mfcc_scores),
                    np.mean(cnn_scores),
                    np.mean(lstm_scores),
                    np.mean(ecapa_scores)
                ],

                theta=[
                    "MFCC",
                    "CNN",
                    "LSTM",
                    "ECAPA"
                ],

                fill='toself',

                name='Agents'
            )
        )

        radar.update_layout(

            title="Overall Agent Performance Radar",

            polar=dict(
                radialaxis=dict(
                    visible=True
                )
            )
        )

        st.plotly_chart(
            radar,
            use_container_width=True
        )

        # =================================================
        # BEST AGENT
        # =================================================

        agent_means = {

            "MFCC": np.mean(mfcc_scores),

            "CNN": np.mean(cnn_scores),

            "LSTM": np.mean(lstm_scores),

            "ECAPA": np.mean(ecapa_scores)
        }

        best_agent = max(
            agent_means,
            key=agent_means.get
        )

        best_score = agent_means[best_agent]

        st.markdown("---")

        st.header("🏆 Best Performing Agent")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Best Agent",
                best_agent
            )

        with col2:

            st.metric(
                "Average Similarity",
                round(best_score, 3)
            )

        best_df = pd.DataFrame({

            "Agent": list(agent_means.keys()),

            "Average Score": list(agent_means.values())
        })

        fig_best = px.bar(

            best_df,

            x="Agent",

            y="Average Score",

            text_auto=True,

            title="Average Performance of All Agents"
        )

        st.plotly_chart(
            fig_best,
            use_container_width=True
        )

    # =====================================================
    # TAB 3
    # =====================================================

    with tab3:

        st.header("🎵 Mel Spectrograms")

        for idx, signal in enumerate(audio_signals):

            st.subheader(
                f"Input {idx+1}"
            )

            mel = librosa.feature.melspectrogram(

                y=signal,

                sr=TARGET_SR
            )

            mel_db = librosa.power_to_db(
                mel,
                ref=np.max
            )

            fig, ax = plt.subplots(
                figsize=(12,4)
            )

            img = librosa.display.specshow(

                mel_db,

                sr=TARGET_SR,

                x_axis='time',

                y_axis='mel',

                ax=ax
            )

            fig.colorbar(img, ax=ax)

            st.pyplot(fig)

else:

    st.warning(
        "Please record/upload at least 2 voice inputs"
    )

# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown("""

<center>

### ROBOVOX Multi-Agent Speaker Verification System

Research Grade AI Audio Intelligence Platform

</center>

""", unsafe_allow_html=True)