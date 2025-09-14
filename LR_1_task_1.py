import numpy as np
from sklearn import preprocessing
from sklearn.preprocessing import LabelEncoder

# Вихідні дані (4×3)
input_data = np.array([
    [1.3, -3.9,  6.5],
    [-4.9,  -2.2, 1.3],
    [2.2,  6.5,  -6.1],
    [-5.4, -1.4, 2.2],
], dtype=float)

# 2.1.1 Бінаризація
data_binarized = preprocessing.Binarizer(threshold=1.1).transform(input_data)
print("\nBinarized data:\n", data_binarized)

# 2.1.2 Виключення середнього
print("\nBEFORE:")
print("Mean =", input_data.mean(axis=0))
print("Std deviation =", input_data.std(axis=0))

data_scaled = preprocessing.scale(input_data)  # стандартне масштабування (zero mean, unit std)
print("\nAFTER:")
print("Mean =", data_scaled.mean(axis=0))
print("Std deviation =", data_scaled.std(axis=0))

# 2.1.3 Масштабування MinMax до [0,1]
scaler = preprocessing.MinMaxScaler(feature_range=(0, 1))
data_scaled_minmax = scaler.fit_transform(input_data)
print("\nMin-max scaled data:\n", data_scaled_minmax)

# 2.1.4 Нормалізація L1 та L2
data_normalized_l1 = preprocessing.normalize(input_data, norm="l1")
data_normalized_l2 = preprocessing.normalize(input_data, norm="l2")
print("\nL1 normalized data:\n", data_normalized_l1)
print("\nL2 normalized data:\n", data_normalized_l2)

# 2.1.5 Кодування міток (Label Encoding)
input_labels = ["red", "black", "red", "green", "black", "yellow", "white"]
encoder = LabelEncoder().fit(input_labels)
print("\nLabel mapping:")
for i, item in enumerate(encoder.classes_):
    print(item, "-->", i)

test_labels = ["green", "red", "black"]
encoded_values = encoder.transform(test_labels)
print("\nLabels =", test_labels)
print("Encoded values =", list(encoded_values))

encoded_numbers = [3, 0, 4, 1]
decoded = encoder.inverse_transform(encoded_numbers)
print("\nEncoded values =", encoded_numbers)
print("Decoded labels =", list(decoded))