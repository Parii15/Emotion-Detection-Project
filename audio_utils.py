import librosa
import numpy as np

import librosa
import numpy as np

def extract_features(y, sr):
    try:
        y = np.array(y, dtype=float)
        y, _ = librosa.effects.trim(y)

        if y.ndim > 1:
            y = np.mean(y, axis=1)

        if np.max(np.abs(y)) > 0:
            y = y - np.mean(y)
            y = y / np.max(np.abs(y))

        # MFCC
        mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40), axis=1)

        # Chroma
        stft = np.abs(librosa.stft(y))
        chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sr), axis=1)

        # Mel Spectrogram
        mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr), axis=1)

        # Zero Crossing Rate
        zcr = np.mean(librosa.feature.zero_crossing_rate(y), axis=1)

        # Combine
        features = np.hstack([mfcc, chroma, mel, zcr])

        return features

    except Exception as e:
        print(f"Error in feature extraction: {e}")
        return None