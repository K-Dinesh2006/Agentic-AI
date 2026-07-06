# =========================================================
# ADVANCED MFCC AGENT
# =========================================================

import numpy as np
import librosa

from sklearn.metrics.pairwise import cosine_similarity

# =========================================================
# MFCC AGENT
# =========================================================

def mfcc_agent(audio1, audio2):

    # =====================================================
    # EXTRACT MFCC
    # =====================================================

    mfcc1 = librosa.feature.mfcc(

        y=audio1,

        sr=16000,

        n_mfcc=40
    )

    mfcc2 = librosa.feature.mfcc(

        y=audio2,

        sr=16000,

        n_mfcc=40
    )

    # =====================================================
    # MEAN FEATURES
    # =====================================================

    mfcc1_mean = np.mean(
        mfcc1,
        axis=1
    )

    mfcc2_mean = np.mean(
        mfcc2,
        axis=1
    )

    # =====================================================
    # COSINE SIMILARITY
    # =====================================================

    cosine_score = cosine_similarity(

        [mfcc1_mean],

        [mfcc2_mean]

    )[0][0]

    cosine_score = (
        cosine_score + 1
    ) / 2

    # =====================================================
    # EUCLIDEAN DISTANCE
    # =====================================================

    distance = np.linalg.norm(

        mfcc1_mean - mfcc2_mean
    )

    distance_score = 1 / (
        1 + distance
    )

    # =====================================================
    # VARIANCE DIFFERENCE
    # =====================================================

    variance_diff = abs(

        np.var(mfcc1_mean) -

        np.var(mfcc2_mean)
    )

    variance_score = 1 / (
        1 + variance_diff
    )

    # =====================================================
    # DYNAMIC FUSION
    # =====================================================

    final_score = (

        0.45 * cosine_score +

        0.35 * distance_score +

        0.20 * variance_score
    )

    # =====================================================
    # SPEAKER DIFFERENTIATION BOOST
    # =====================================================

    spectral_diff = np.mean(
        np.abs(
            mfcc1_mean - mfcc2_mean
        )
    )

    if spectral_diff > 15:

        final_score *= 0.65

    elif spectral_diff > 10:

        final_score *= 0.78

    elif spectral_diff > 5:

        final_score *= 0.90

    # =====================================================
    # SAME SPEAKER BOOST
    # =====================================================

    if spectral_diff < 3:

        final_score += 0.08

    # =====================================================
    # CLAMP
    # =====================================================

    final_score = np.clip(

        final_score,

        0.05,

        0.95
    )

    return float(final_score)