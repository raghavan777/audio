import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import pearsonr
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean

def cosine_mfcc_similarity(mfcc1, mfcc2):
    m1 = mfcc1.mean(axis=1).reshape(1,-1)
    m2 = mfcc2.mean(axis=1).reshape(1,-1)
    return cosine_similarity(m1, m2)[0][0]

def fft_correlation(fft1, fft2):
    min_len = min(len(fft1), len(fft2))
    corr, _ = pearsonr(fft1[:min_len], fft2[:min_len])
    return corr

def euclidean_mfcc_distance(mfcc1, mfcc2):
    m1 = mfcc1.mean(axis=1)
    m2 = mfcc2.mean(axis=1)
    return np.linalg.norm(m1-m2)

def dtw_distance(mfcc1, mfcc2):
    distance, _ = fastdtw(mfcc1.T, mfcc2.T, dist=euclidean)
    return distance
