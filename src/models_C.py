from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import mode


def evaluate_model(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")

    return acc, f1


def run_supervised_models(X_train, X_test, y_train, y_test):
    results = {}

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    acc, f1 = evaluate_model(lr, X_train, X_test, y_train, y_test)
    results["LogReg"] = (acc, f1)

    # Linear SVM
    svm_linear = SVC(kernel="linear")
    acc, f1 = evaluate_model(svm_linear, X_train, X_test, y_train, y_test)
    results["SVM-Linear"] = (acc, f1)

    # RBF, SVM
    svm_rbf = SVC(kernel="rbf")
    acc, f1 = evaluate_model(svm_rbf, X_train, X_test, y_train, y_test)
    results["SVM-RBF"] = (acc, f1)

    # KNN
    knn = KNeighborsClassifier(n_neighbors=5)
    acc, f1 = evaluate_model(knn, X_train, X_test, y_train, y_test)
    results["KNN"] = (acc, f1)

    return results


def run_kmeans(X_train, X_test, y_train, y_test, n_clusters=5):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)

    kmeans.fit(X_train)

    # predicting clusters
    train_clusters = kmeans.predict(X_train)
    test_clusters = kmeans.predict(X_test)

    # mapping clusters to labels
    label_map = {}
    for i in range(n_clusters):
        mask = (train_clusters == i)
        if sum(mask) == 0:
            continue
        label_map[i] = mode(y_train[mask], keepdims=True)[0][0]

    mapped_preds = [label_map.get(c, 0) for c in test_clusters]

    acc = accuracy_score(y_test, mapped_preds)
    f1 = f1_score(y_test, mapped_preds, average="macro")

    return acc, f1