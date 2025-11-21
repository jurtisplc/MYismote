import numpy as np
import random


def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


def k_nearest_neighbors(samples, index, k):
    distances = []
    for i in range(len(samples)):
        if i == index:
            continue
        dist = euclidean_distance(samples[index], samples[i])
        distances.append((dist, i))

    distances.sort()  
    neighbors = [distances[i][1] for i in range(k)]
    return neighbors


def Populate(N, i, nnarray, Sample, Synthetic, newindex):
    numattrs = Sample.shape[1]
    k = len(nnarray)

    while N != 0:
        nn = random.randint(0, k - 1)           
        diff = Sample[nnarray[nn]] - Sample[i]  
        gap = random.random()                   

        Synthetic[newindex] = Sample[i] + gap * diff
        newindex += 1
        N -= 1

    return newindex


def SMOTE(Sample, N_percent, k):
    Sample = np.array(Sample)
    T = len(Sample)                 
    numattrs = Sample.shape[1]
    if N_percent < 100:
        np.random.shuffle(Sample)
        T = int((N_percent / 100.0) * T)
        Sample = Sample[:T]
        N_percent = 100

    
    N = N_percent // 100  

    total_new = N * T
    Synthetic = np.zeros((total_new, numattrs))
    newindex = 0

   
    for i in range(T):
        nnarray = k_nearest_neighbors(Sample, i, k)
        newindex = Populate(N, i, nnarray, Sample, Synthetic, newindex)

    return Synthetic


