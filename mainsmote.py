import pandas as pd
import numpy as np
from collections import Counter

from sklearn.model_selection import train_test_split
import pre_smote
import SMOTE_tucode

(X_train, X_test, y_train, y_test, imb, maj_class, min_class) = pre_smote.dataset('train.CSV')

data = pd.read_csv('t_last.csv', encoding='gbk')

print("======== Dữ liệu ban đầu (trước SMOTE) ==========")
print(f"Lớp đa số: {maj_class} | Lớp thiểu số: {min_class}")
print(f"Phân bố tập Train (y_train): {Counter(y_train)}")
print(f"Phân bố tập Test (y_test):  {Counter(y_test)}")

K_neighbor = 5
# Lọc ra các mẫu thiểu số
X_train_minority  = X_train[y_train == min_class]

#Tính toán N%
count_majority = Counter(y_train)[maj_class]
count_minority = Counter(y_train)[min_class]

if count_minority == 0 or count_minority >= count_majority:
    print("\nKhông cần SMOTE.")
    X_train_final = X_train
    y_train_final = y_train
else:
    # Tính N% để 2 lớp bằng nhau
    N_percent = int((count_majority - count_minority) / count_minority) * 100
    print(f"\nPhát hiện mất cân bằng. Đang chạy SMOTE với N = {N_percent}%...")
    
    # 2a. Gọi hàm SMOTE "thuần" của em
    synthetic_samples = SMOTE_tucode.smote(X_train_minority, N_percent, K_neighbor)
    
    print(f"Đã tạo ra {synthetic_samples.shape[0]} mẫu tổng hợp mới.")
    
    # 2b. Tạo nhãn cho các mẫu mới (đều là lớp thiểu số)
    synthetic_labels = np.array([min_class] * synthetic_samples.shape[0])
    
    # 2c. Gộp các mẫu mới vào tập train
    X_train_final = np.vstack((X_train, synthetic_samples))
    y_train_final = np.hstack((y_train, synthetic_labels))

print("\n--- Dữ liệu cuối cùng (sau SMOTE) ---")
print(f"Phân bố tập Train (y_train_final): {Counter(y_train_final)}")
print(f"Phân bố tập Test (y_test):       {Counter(y_test)} (Không đổi)")
