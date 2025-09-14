import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score, f1_score, roc_curve, roc_auc_score

SURNAME = "student"  # змініть на своє прізвище латинкою за потреби

def find_TP(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return int(np.sum((y_true == 1) & (y_pred == 1)))

def find_FN(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return int(np.sum((y_true == 1) & (y_pred == 0)))

def find_FP(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return int(np.sum((y_true == 0) & (y_pred == 1)))

def find_TN(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return int(np.sum((y_true == 0) & (y_pred == 0)))

def find_conf_matrix_values(y_true, y_pred):
    TP = find_TP(y_true, y_pred)
    FN = find_FN(y_true, y_pred)
    FP = find_FP(y_true, y_pred)
    TN = find_TN(y_true, y_pred)
    return TP, FN, FP, TN

def student_confusion_matrix(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return np.array([[TN, FP], [FN, TP]], dtype=int)

def my_accuracy_score(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return (TP + TN) / (TP + TN + FP + FN)

def my_recall_score(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return TP / (TP + FN) if (TP + FN) else 0.0

def my_precision_score(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return TP / (TP + FP) if (TP + FP) else 0.0

def my_f1_score(y_true, y_pred):
    r = my_recall_score(y_true, y_pred)
    p = my_precision_score(y_true, y_pred)
    return 2 * p * r / (p + r) if (p + r) else 0.0

df = pd.read_csv("data/data_metrics.csv")
thresh = 0.5
df["predicted_RF"] = (df.model_RF >= thresh).astype(int)
df["predicted_LR"] = (df.model_LR >= thresh).astype(int)

# Перевірки узгодженості з sklearn
assert np.array_equal(student_confusion_matrix(df.actual_label.values, df.predicted_RF.values),
                      confusion_matrix(df.actual_label.values, df.predicted_RF.values))
assert np.array_equal(student_confusion_matrix(df.actual_label.values, df.predicted_LR.values),
                      confusion_matrix(df.actual_label.values, df.predicted_LR.values))

assert abs(my_accuracy_score(df.actual_label.values, df.predicted_RF.values) -
           accuracy_score(df.actual_label.values, df.predicted_RF.values)) < 1e-12
assert abs(my_accuracy_score(df.actual_label.values, df.predicted_LR.values) -
           accuracy_score(df.actual_label.values, df.predicted_LR.values)) < 1e-12

assert abs(my_recall_score(df.actual_label.values, df.predicted_RF.values) -
           recall_score(df.actual_label.values, df.predicted_RF.values)) < 1e-12
assert abs(my_recall_score(df.actual_label.values, df.predicted_LR.values) -
           recall_score(df.actual_label.values, df.predicted_LR.values)) < 1e-12

assert abs(my_precision_score(df.actual_label.values, df.predicted_RF.values) -
           precision_score(df.actual_label.values, df.predicted_RF.values)) < 1e-12
assert abs(my_precision_score(df.actual_label.values, df.predicted_LR.values) -
           precision_score(df.actual_label.values, df.predicted_LR.values)) < 1e-12

assert abs(my_f1_score(df.actual_label.values, df.predicted_RF.values) -
           f1_score(df.actual_label.values, df.predicted_RF.values)) < 1e-12
assert abs(my_f1_score(df.actual_label.values, df.predicted_LR.values) -
           f1_score(df.actual_label.values, df.predicted_LR.values)) < 1e-12

print("scores with threshold = 0.5")
print("Accuracy RF: %.3f" % my_accuracy_score(df.actual_label.values, df.predicted_RF.values))
print("Recall RF: %.3f" % my_recall_score(df.actual_label.values, df.predicted_RF.values))
print("Precision RF: %.3f" % my_precision_score(df.actual_label.values, df.predicted_RF.values))
print("F1 RF: %.3f" % my_f1_score(df.actual_label.values, df.predicted_RF.values))
print("")

print("scores with threshold = 0.25")
pred_RF_025 = (df.model_RF >= 0.25).astype(int).values
print("Accuracy RF: %.3f" % my_accuracy_score(df.actual_label.values, pred_RF_025))
print("Recall RF: %.3f" % my_recall_score(df.actual_label.values, pred_RF_025))
print("Precision RF: %.3f" % my_precision_score(df.actual_label.values, pred_RF_025))
print("F1 RF: %.3f" % my_f1_score(df.actual_label.values, pred_RF_025))

# ROC / AUC
fpr_RF, tpr_RF, thresholds_RF = roc_curve(df.actual_label.values, df.model_RF.values)
fpr_LR, tpr_LR, thresholds_LR = roc_curve(df.actual_label.values, df.model_LR.values)
auc_RF = roc_auc_score(df.actual_label.values, df.model_RF.values)
auc_LR = roc_auc_score(df.actual_label.values, df.model_LR.values)

import matplotlib.pyplot as plt
plt.plot(fpr_RF, tpr_RF, label=f'RF AUC: {auc_RF:.3f}')
plt.plot(fpr_LR, tpr_LR, label=f'LR AUC: {auc_LR:.3f}')
plt.plot([0,1], [0,1], 'k-', label='random')
plt.plot([0,0,1,1], [0,1,1,1], 'g-', label='perfect')
plt.legend()
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.tight_layout()
plt.savefig("outputs/task5_roc.png", dpi=150)
print("Saved: outputs/task5_roc.png")
plt.close()