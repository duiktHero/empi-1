import argparse
import numpy as np
from pathlib import Path
from sklearn import preprocessing

parser = argparse.ArgumentParser(description="Попередня обробка для варіантних даних (4×3 + threshold).")
parser.add_argument("--variant-file", type=str, default="data/variant_01.txt", help="Шлях до файлу з 12 числами + threshold")
parser.add_argument("--values", type=float, nargs=12, help="12 чисел для матриці 4×3 через пробіл")
parser.add_argument("--threshold", type=float, help="Поріг бінаризації (якщо не вказано, використаємо 2.1 або з файлу)")
args = parser.parse_args()

values = None
thr = args.threshold

if args.values:
    values = np.array(args.values, dtype=float)
else:
    text = Path(args.variant_file).read_text(encoding="utf-8")
    # Очікується формат: "v1 v2 ... v12 | threshold=2.2"
    left, *rest = text.strip().split("|")
    values = np.array([float(x) for x in left.strip().split()], dtype=float)
    if rest:
        try:
            key, val = rest[0].split("=", 1)
            if key.strip().lower().startswith("threshold"):
                thr = float(val.strip())
        except Exception:
            pass

if values.size != 12:
    raise SystemExit("Очікується рівно 12 чисел для матриці 4×3")

input_data = values.reshape(4, 3)
threshold = float(thr) if thr is not None else 2.1

print("Input data (4×3):\n", input_data)
print("Threshold:", threshold)

# Бінаризація
data_binarized = preprocessing.Binarizer(threshold=threshold).transform(input_data)
print("\nBinarized data:\n", data_binarized)

# Виключення середнього та стандартне масштабування
data_scaled = preprocessing.scale(input_data)
print("\nAfter scaling:")
print("Mean =", data_scaled.mean(axis=0))
print("Std deviation =", data_scaled.std(axis=0))

# Масштабування MinMax
minmax = preprocessing.MinMaxScaler()
data_scaled_minmax = minmax.fit_transform(input_data)
print("\nMin-max scaled data:\n", data_scaled_minmax)

# Нормалізації
data_normalized_l1 = preprocessing.normalize(input_data, norm="l1")
data_normalized_l2 = preprocessing.normalize(input_data, norm="l2")
print("\nL1 normalized data:\n", data_normalized_l1)
print("\nL2 normalized data:\n", data_normalized_l2)