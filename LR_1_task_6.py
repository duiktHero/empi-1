import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from utilities import visualize_classifier

data = np.loadtxt("data/data_multivar_nb.txt", delimiter=",")
X, y = data[:, :-1], data[:, -1].astype(int)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# SVM with RBF kernel (common choice)
svm = SVC(kernel='rbf', gamma='scale', C=1.0)
svm.fit(X_train, y_train)
y_pred = svm.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
print(f"SVM — Accuracy: {acc:.3f}, Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}")

visualize_classifier(svm, X_test, y_test,
                     title="SVM (RBF) — decision boundaries (test set)",
                     save_path="outputs/task6_svm_test.png",
                     show=False)
print("Saved: outputs/task6_svm_test.png")

# Also train/test NB on the same split for fair comparison
from sklearn.naive_bayes import GaussianNB
nb = GaussianNB().fit(X_train, y_train)
y_pred_nb = nb.predict(X_test)
acc_nb = accuracy_score(y_test, y_pred_nb)
prec_nb = precision_score(y_test, y_pred_nb, average='weighted', zero_division=0)
rec_nb = recall_score(y_test, y_pred_nb, average='weighted', zero_division=0)
f1_nb = f1_score(y_test, y_pred_nb, average='weighted', zero_division=0)
print(f"Naive Bayes — Accuracy: {acc_nb:.3f}, Precision: {prec_nb:.3f}, Recall: {rec_nb:.3f}, F1: {f1_nb:.3f}")