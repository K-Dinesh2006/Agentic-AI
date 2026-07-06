# =========================================================
# ECAPA AGENT
# Deep Speaker Embedding Refinement
# =========================================================

import numpy as np

# =========================================================
# ECAPA AGENT
# =========================================================

def ecapa_agent(similarity):

    # =====================================================
    # INITIAL EMBEDDING SCORE
    # =====================================================

    score = float(similarity)

    # =====================================================
    # CHANNEL ATTENTION SIMULATION
    # =====================================================

    attention_weight = np.tanh(score)

    # =====================================================
    # EMBEDDING ENHANCEMENT
    # =====================================================

    if score > 0.65:

        attention_weight += 0.04

    if score > 0.80:

        attention_weight += 0.05

    if score > 0.90:

        attention_weight += 0.03

    # =====================================================
    # FEATURE AGGREGATION
    # =====================================================

    aggregated_score = np.mean([

        score,

        attention_weight
    ])

    # =====================================================
    # SPEAKER CONFIDENCE
    # =====================================================

    confidence = aggregated_score * 0.98

    final_score = np.mean([

        aggregated_score,

        confidence
    ])

    # =====================================================
    # CLAMP
    # =====================================================

    final_score = np.clip(

        final_score,

        0.0,

        1.0
    )

    return float(final_score)