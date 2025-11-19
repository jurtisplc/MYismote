# -*- coding: utf-8 -*-
"""
Created on Fri Sep  1 11:06:51 2023

@author: 楠木
"""
from sklearn.preprocessing import LabelEncoder # Để chuyển chuỗi thành số nguyên
import pandas as pd # Thư viện xử lý dữ liệu dạng bảng
from sklearn.preprocessing import MinMaxScaler # Chuẩn hóa giá trị về khoảng [0, 1]
import numpy as np # Thư viện xử lý mảng số học
from sklearn.model_selection import train_test_split # Thư viện chia dữ liệu thành tập huấn luyện và tập kiểm tra


def dataset(file):
    data = pd.read_csv(file, encoding='gbk')

    # Encode string columns
    label_encoder = LabelEncoder()
    for column in data.columns:
        if data[column].dtype == 'object':
            data[column] = label_encoder.fit_transform(data[column])

    # Split X - y
    y = data.iloc[:, -1].values
    X = data.iloc[:, :-1].values

    # Đếm số lượng mỗi nhãn
    unique, counts = np.unique(y, return_counts=True)
    class_counts = dict(zip(unique, counts))

    # Lớp chiếm đa số
    majority_class = max(class_counts, key=class_counts.get)
    minority_class = min(class_counts, key=class_counts.get)
    # Độ lệch
    imbalance = max(counts) - min(counts)


    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify = y
    )
        # Scaling
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test, imbalance, majority_class, minority_class



