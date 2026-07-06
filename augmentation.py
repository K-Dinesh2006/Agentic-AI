import numpy as np

def add_noise(audio):

    noise = np.random.randn(
        len(audio)
    )

    return audio + 0.005 * noise
