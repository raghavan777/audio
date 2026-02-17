from modules.preprocessing import preprocess_audio
from modules.features import extract_mfcc, extract_fft
from modules.visualize import plot_spectrogram, plot_fft
from modules.similarity import cosine_mfcc_similarity, fft_correlation, euclidean_mfcc_distance, dtw_distance
import matplotlib.pyplot as plt

# Load + preprocess
y1, sr1 = preprocess_audio("audios/audio1.wav")
y2, sr2 = preprocess_audio("audios/audio2.wav")

# Feature extraction
mfcc1 = extract_mfcc(y=y1, sr=sr1)
mfcc2 = extract_mfcc(y=y2, sr=sr2)
freqs1, fft1 = extract_fft(y1, sr1)
freqs2, fft2 = extract_fft(y2, sr2)

# Similarity results
print("Cosine Similarity:", cosine_mfcc_similarity(mfcc1, mfcc2))
print("FFT Correlation:", fft_correlation(fft1, fft2))
print("Euclidean Distance:", euclidean_mfcc_distance(mfcc1, mfcc2))
print("DTW Distance:", dtw_distance(mfcc1, mfcc2))

# Visuals
plot_spectrogram(y1, sr1, "Spectrogram - Audio 1")
plot_spectrogram(y2, sr2, "Spectrogram - Audio 2")

plt.figure(figsize=(10,4))
plot_fft(freqs1, fft1, "Audio 1")
plot_fft(freqs2, fft2, "Audio 2")
plt.legend()
plt.title("FFT Comparison")
plt.show()
