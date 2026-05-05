import numpy as np
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def apply_svd(X_train, X_test, n_components):
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    X_train_red = svd.fit_transform(X_train)
    X_test_red = svd.transform(X_test)

    return X_train_red, X_test_red, svd.explained_variance_ratio_


def apply_pca(X_train, X_test, n_components):
    pca = PCA(n_components=n_components, random_state=42)
    X_train_red = pca.fit_transform(X_train)
    X_test_red = pca.transform(X_test)

    return X_train_red, X_test_red, pca.explained_variance_ratio_


def evaluate_reduction(X_train, X_test, y_train, y_test):
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    return accuracy_score(y_test, preds)