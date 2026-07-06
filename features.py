import librosa
import numpy as np

TARGET_SR = 16000

def extract_mfcc(audio):

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=TARGET_SR,
        n_mfcc=13
    )

    return np.mean(
        mfcc,
        axis=1
    )
