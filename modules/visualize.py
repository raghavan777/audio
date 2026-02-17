import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from modules.features import extract_chroma, extract_rmse

def plot_spectrogram(y, sr, title):
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    plt.figure(figsize=(10,4))
    librosa.display.specshow(S, sr=sr, x_axis='time', y_axis='hz')
    plt.colorbar()
    plt.title(title)
    plt.show()

def plot_chroma(y, sr, title):
    chroma = extract_chroma(y, sr)
    plt.figure(figsize=(10,4))
    librosa.display.specshow(chroma, x_axis='time', y_axis='chroma', sr=sr)
    plt.colorbar()
    plt.title(title)
    plt.show()

def plot_fft(freqs, fft, label):
    plt.plot(freqs, fft, alpha=0.6, label=label)
    plt.xlim([0,4000])
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Amplitude")
