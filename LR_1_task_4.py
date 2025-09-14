import numpy as np
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from utilities import visualize_classifier

input_file = "data/data_multivar_nb.txt"
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1].astype(int)

classifier = GaussianNB()
classifier.fit(X, y)
y_pred = classifier.predict(X)

acc = 100.0 * (y == y_pred).sum() / X.shape[0]
print("Accuracy of Naive Bayes classifier = ", round(acc, 2), "%")

visualize_classifier(classifier, X, y,
                     title="Gaussian Naive Bayes — decision boundaries (all data)",
                     save_path="outputs/task4_nb_all.png",
                     show=False)
print("Saved: outputs/task4_nb_all.png")

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=3, stratify=y)
classifier_new = GaussianNB()
classifier_new.fit(X_train, y_train)
y_test_pred = classifier_new.predict(X_test)

acc2 = accuracy_score(y_test, y_test_pred)
prec = precision_score(y_test, y_test_pred, average='weighted', zero_division=0)
rec = recall_score(y_test, y_test_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_test_pred, average='weighted', zero_division=0)

print(f"Accuracy (holdout): {acc2:.3f}")
print(f"Precision (weighted): {prec:.3f}")
print(f"Recall (weighted): {rec:.3f}")
print(f"F1 (weighted): {f1:.3f}")

visualize_classifier(classifier_new, X_test, y_test,
                     title="Gaussian Naive Bayes — decision boundaries (test set)",
                     save_path="outputs/task4_nb_test.png",
                     show=False)
print("Saved: outputs/task4_nb_test.png")

# Cross-validation
num_folds = 3
accuracy_values = cross_val_score(classifier, X, y, scoring='accuracy', cv=num_folds)
precision_values = cross_val_score(classifier, X, y, scoring='precision_weighted', cv=num_folds)
recall_values = cross_val_score(classifier, X, y, scoring='recall_weighted', cv=num_folds)
f1_values = cross_val_score(classifier, X, y, scoring='f1_weighted', cv=num_folds)
print(f"CV (k={num_folds}) -> Accuracy: {100*accuracy_values.mean():.2f}%")
print(f"CV (k={num_folds}) -> Precision: {100*precision_values.mean():.2f}%")
print(f"CV (k={num_folds}) -> Recall: {100*recall_values.mean():.2f}%")
print(f"CV (k={num_folds}) -> F1: {100*f1_values.mean():.2f}%")