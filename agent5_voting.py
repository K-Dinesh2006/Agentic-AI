import numpy as np

def voting_agent(scores):

    weights = [

        0.2,   # MFCC

        1.2,   # CNN

        1.2,   # LSTM

        4.0    # ECAPA
    ]

    final_score = np.average(
        scores,
        weights=weights
    )

    return float(final_score)