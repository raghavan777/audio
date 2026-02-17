import numpy as np
import librosa
import librosa.feature

def extract_fft(y, sr):
    fft = np.abs(np.fft.fft(y))
    freqs = np.fft.fftfreq(len(fft), 1/sr)
    return freqs, fft

def extract_mfcc(y, sr, n_mfcc=13):
    return librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)

def extract_chroma(y, sr):
    stft = np.abs(librosa.stft(y))
    return librosa.feature.chroma_stft(S=stft, sr=sr)

def extract_spectral_centroid(y, sr):
    return librosa.feature.spectral_centroid(y=y, sr=sr)

def extract_spectral_bandwidth(y, sr):
    return librosa.feature.spectral_bandwidth(y=y, sr=sr)

def extract_zero_crossing(y):
    return librosa.feature.zero_crossing_rate(y)

def extract_rmse(y):
    return librosa.feature.rms(y=y)
