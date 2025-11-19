import numpy as np
from sklearn.neighbors import NearestNeighbors
import random 
"""
Arguments:
    minority_samples (numpy.array): Mảng 2D (T, num_attrs) chứa các mẫu của lớp thiểu số.
    N (int): Tỷ lệ % SMOTE mong muốn (ví dụ: 100, 200, 300).
    k (int): Số láng giềng gần nhất để xem xét. [cite: 284]
    
Returns:
    numpy.array: Mảng 2D chứa các mẫu tổng hợp mới.

"""
def smote(minority_samples,N, k): 
    # T là số lượng mẫu thiểu số ban đầu
    T = minority_samples.shape[0]
    if N < 100:
        indices = np.random.permutation(T)
        T_new = int((N/100)*T)
        minority_samples = minority_samples[indices[:T_new]]
        T = T_new
        N = 100
    num_new_per_samples = int(N/100)
    synthtic_samples = []
    num_attrs = minority_samples.shape[1]

    for i in range(T):
        sample = minority_samples[i]

        distances = np.linalg.norm(minority_samples - sample, axis = 1)

        knn_indices = np.argsort(distances)[1 : k+1]
    
        temp_n = num_new_per_samples
    
    while temp_n > 0:
        nn_index = random.choice(knn_indices)
        neighbor = minority_samples[nn_index]

        new_sample = np.zeros(num_attrs)

        for atrr in range(num_attrs):
            dif = neighbor[atrr] - new_sample[atrr]

            gap = random.random()

            new_sample[atrr] = sample[atrr] + gap*dif
        synthtic_samples.append(new_sample)
        temp_n -= 1
    return np.array(synthtic_samples)
