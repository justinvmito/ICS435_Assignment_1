import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, accuracy_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

# Load the dataset
X, y = load_breast_cancer(return_X_y = True)

# Partition the dataset into the training and test groups
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)
scaler = StandardScaler()
scaler.fit_transform(X_train)

for i in range(1, 16):
    knn = KNeighborsClassifier(n_neighbors = i)
    knn.fit(X_train, y_train)
    predictions = knn.predict(X_test)
    print("n_neighbors: " + str(i))
    print("Accuracy: " + str(knn.score(X_test, y_test)))
    print("Precision: " + str(precision_score(y_test, predictions)))
    print("Recall: " + str(recall_score(y_test, predictions)))
    print("F1: " + str(f1_score(y_test, predictions)))
    
print()
# Measures the performance of the decision trees without a max depth
# This block is used for the default hyperparameters where there is no max depth
dTree = DecisionTreeClassifier() 
dTree.fit(X_train, y_train)
predictions = dTree.predict(X_test)
print("max_depth: None")
print("Accuracy: " + str(accuracy_score(y_test, predictions)))
print("Precision: " + str(precision_score(y_test, predictions)))
print("Recall: " + str(recall_score(y_test, predictions)))
print("F1: " + str(f1_score(y_test, predictions)))

# Covers trees with max depths from 1 to 5 in descending order, since the default is infinity
for i in range(5, 0, -1):
    dTree = DecisionTreeClassifier(max_depth = i) 
    dTree.fit(X_train, y_train)
    predictions = dTree.predict(X_test)
    print("max_depth: " + str(i))
    print("Accuracy: " + str(accuracy_score(y_test, predictions)))
    print("Precision: " + str(precision_score(y_test, predictions)))
    print("Recall: " + str(recall_score(y_test, predictions)))
    print("F1: " + str(f1_score(y_test, predictions))) 

print()

# Measures the performance of the random forests with max depths 10-1
rFor = RandomForestClassifier(n_estimators=100)
rFor.fit(X_train, y_train)
predictions = rFor.predict(X_test)
print("Default hyperparameters")
print("Accuracy: " + str(accuracy_score(y_test, predictions)))
print("Precision: " + str(precision_score(y_test, predictions)))
print("Recall: " + str(recall_score(y_test, predictions)))
print("F1: " + str(f1_score(y_test, predictions))) 
for i in range(5, 0, -1):
    for k in range(5, 1, -1):
        rFor = RandomForestClassifier(n_estimators=100, max_depth = i, min_samples_split = k)
        rFor.fit(X_train, y_train)
        predictions = rFor.predict(X_test)
        print("max_depth: " + str(i))
        print("min_samples_split: " + str(k))
        print("Accuracy: " + str(accuracy_score(y_test, predictions)))
        print("Precision: " + str(precision_score(y_test, predictions)))
        print("Recall: " + str(recall_score(y_test, predictions)))
        f1 = f1_score(y_test, predictions)
        print("F1: " + str(f1))




# Block to generate the Confusion Matrix for the KNN classifier
knn = KNeighborsClassifier(n_neighbors = 5)
knn.fit(X_train, y_train)
predictions = knn.predict(X_test)
cm = confusion_matrix(y_test, predictions)
disp = ConfusionMatrixDisplay(confusion_matrix = cm, display_labels = ['Malignant', 'Benign'])
disp.plot()
disp.ax_.set_title("KNN")
print("KNN Default")
print("Accuracy: " + str(accuracy_score(y_test, predictions)))
print("Precision: " + str(precision_score(y_test, predictions)))
print("Recall: " + str(recall_score(y_test, predictions)))
print("F1: " + str(f1_score(y_test, predictions))) 

# Block to generate the Confusion Matrix for the Decision Trees classifier
dTree = DecisionTreeClassifier() 
dTree.fit(X_train, y_train)
predictions = dTree.predict(X_test)
cm = confusion_matrix(y_test, predictions)
disp = ConfusionMatrixDisplay(confusion_matrix = cm, display_labels = ['Malignant', 'Benign'])
disp.plot()
disp.ax_.set_title("Decision Tree")
print("Decision Tree Default")
print("Accuracy: " + str(accuracy_score(y_test, predictions)))
print("Precision: " + str(precision_score(y_test, predictions)))
print("Recall: " + str(recall_score(y_test, predictions)))
print("F1: " + str(f1_score(y_test, predictions))) 

# Block to generate the Confusion Matrix for the Random Forest Classifier, using the previously identified "best" hyperparameters
rFor = RandomForestClassifier(n_estimators=100)
rFor.fit(X_train, y_train)
predictions = rFor.predict(X_test)
cm = confusion_matrix(y_test, predictions)
disp = ConfusionMatrixDisplay(confusion_matrix = cm, display_labels = ['Malignant', 'Benign'])
disp.plot()
disp.ax_.set_title("Random Forest")
print("Random Forest Default")
print("Accuracy: " + str(accuracy_score(y_test, predictions)))
print("Precision: " + str(precision_score(y_test, predictions)))
print("Recall: " + str(recall_score(y_test, predictions)))
print("F1: " + str(f1_score(y_test, predictions))) 
print(rFor.classes_)
plt.show()

