import librosa
import noisereduce as nr
import numpy as np

def load_audio(path, sr=16000):
    y, _ = librosa.load(path, sr=sr)
    return y, sr

def trim_silence(y):
    y_trimmed, _ = librosa.effects.trim(y)
    return y_trimmed

def reduce_noise(y, sr):
    reduced = nr.reduce_noise(y=y, sr=sr)
    return reduced

def normalize_volume(y):
    return librosa.util.normalize(y)

def preprocess_audio(path):
    y, sr = load_audio(path)
    y = trim_silence(y)
    y = reduce_noise(y, sr)
    y = normalize_volume(y)
    return y, sr
