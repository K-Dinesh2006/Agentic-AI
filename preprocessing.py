import librosa

TARGET_SR = 16000

def preprocess_audio(path):

    audio, sr = librosa.load(
        path,
        sr=TARGET_SR,
        mono=True
    )

    audio = librosa.util.normalize(audio)

    audio, _ = librosa.effects.trim(
        audio,
        top_db=20
    )

    return audio
