import numpy as np
import librosa


def extract_audio_features(file_path, sr=22050):
    y, _ = librosa.load(file_path, sr=sr, mono=True)

    feature_parts = []

    def add_mean_std(feature_matrix):
        feature_parts.append(np.mean(feature_matrix, axis=1))
        feature_parts.append(np.std(feature_matrix, axis=1))

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    add_mean_std(mfcc)

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    add_mean_std(chroma)

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=40)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    add_mean_std(mel_db)

    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    add_mean_std(spectral_centroid)

    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    add_mean_std(spectral_bandwidth)

    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    add_mean_std(spectral_rolloff)

    zero_crossing_rate = librosa.feature.zero_crossing_rate(y)
    add_mean_std(zero_crossing_rate)

    rms = librosa.feature.rms(y=y)
    add_mean_std(rms)

    return np.concatenate(feature_parts).astype(np.float32)