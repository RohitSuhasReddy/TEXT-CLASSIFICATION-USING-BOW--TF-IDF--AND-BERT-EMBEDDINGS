import numpy as np
from src.data_loader import load_data
from src.features_A import get_bow, get_tfidf
from src.embeddings_B import get_embeddings
from src.utils import plot_partA_metrics, plot_partB_metrics
from src.models_C import run_supervised_models, run_kmeans
from src.utils import plot_partC_metrics
from src.dimensionality_D import apply_svd, apply_pca, evaluate_reduction
from src.utils import plot_partD_variance, plot_partD_performance
from src.utils import (
    plot_class_distribution,
    plot_text_length,
    plot_length_by_class
)
from src.utils import (
    plot_class_distribution,
    plot_text_length,
    plot_length_by_class,
    plot_top_words_per_class,
    plot_avg_length_per_class
)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


def main():

    # -------------------------
    # Load dataset
    # -------------------------
    df = load_data()

    # -------------------------
    # EDA
    # -------------------------
    plot_class_distribution(df)
    plot_text_length(df)
    plot_length_by_class(df)
    plot_top_words_per_class(df)
    plot_avg_length_per_class(df)

    X_text = df["text"]
    y = df["label"]

    # -------------------------
    # Train-test split
    # -------------------------
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42
    )

    # =========================
    # Part A: Sparse Features
    # =========================

    X_train_bow, bow_vec = get_bow(X_train_text)
    X_test_bow = bow_vec.transform(X_test_text)

    X_train_tfidf, tfidf_vec = get_tfidf(X_train_text)
    X_test_tfidf = tfidf_vec.transform(X_test_text)

    model_bow = LogisticRegression(max_iter=1000)
    model_bow.fit(X_train_bow, y_train)

    model_tfidf = LogisticRegression(max_iter=1000)
    model_tfidf.fit(X_train_tfidf, y_train)

    pred_bow = model_bow.predict(X_test_bow)
    pred_tfidf = model_tfidf.predict(X_test_tfidf)

    acc_bow = accuracy_score(y_test, pred_bow)
    f1_bow = f1_score(y_test, pred_bow, average="macro")

    acc_tfidf = accuracy_score(y_test, pred_tfidf)
    f1_tfidf = f1_score(y_test, pred_tfidf, average="macro")

    print("\n--- Part A Results ---")
    print("BoW -> Accuracy:", acc_bow, "F1:", f1_bow)
    print("TF-IDF -> Accuracy:", acc_tfidf, "F1:", f1_tfidf)

    plot_partA_metrics(acc_bow, acc_tfidf, f1_bow, f1_tfidf)

    # =========================
    # Part B: Embeddings
    # =========================

    X_bert = get_embeddings(X_text)

    X_train_bert, X_test_bert, _, _ = train_test_split(
        X_bert, y, test_size=0.2, random_state=42
    )

    model_bert = LogisticRegression(max_iter=1000)
    model_bert.fit(X_train_bert, y_train)

    pred_bert = model_bert.predict(X_test_bert)

    acc_bert = accuracy_score(y_test, pred_bert)
    f1_bert = f1_score(y_test, pred_bert, average="macro")

    print("\n--- Part B Results ---")
    print("BERT -> Accuracy:", acc_bert, "F1:", f1_bert)

    plot_partB_metrics(
        acc_bow, acc_tfidf, acc_bert,
        f1_bow, f1_tfidf, f1_bert
    )

    # =========================
    # Part C: Models
    # =========================

    print("\n--- Part C Results ---")

    # ---- TF-IDF models ----
    tfidf_results = run_supervised_models(
        X_train_tfidf, X_test_tfidf, y_train, y_test
    )

    kmeans_acc, kmeans_f1 = run_kmeans(
        X_train_tfidf, X_test_tfidf, y_train, y_test
    )
    tfidf_results["KMeans"] = (kmeans_acc, kmeans_f1)

    print("\nTF-IDF Results:")
    for model, (acc, f1) in tfidf_results.items():
        print(f"{model} -> Accuracy: {acc:.4f}, F1: {f1:.4f}")

    plot_partC_metrics(tfidf_results, "TF-IDF Models", "partC_tfidf")


    # ---- BERT models ----
    bert_results = run_supervised_models(
        X_train_bert, X_test_bert, y_train, y_test
    )

    kmeans_acc, kmeans_f1 = run_kmeans(
        X_train_bert, X_test_bert, y_train, y_test
    )
    bert_results["KMeans"] = (kmeans_acc, kmeans_f1)

    print("\nBERT Results:")
    for model, (acc, f1) in bert_results.items():
        print(f"{model} -> Accuracy: {acc:.4f}, F1: {f1:.4f}")

    plot_partC_metrics(bert_results, "BERT Models", "partC_bert")


        # =========================
    # Part D: Dimensionality Reduction
    # =========================

    print("\n--- Part D Results ---")

    components_list = [50, 100, 200, 300]

    # ---- TF-IDF (SVD) ----
    tfidf_variances = []
    tfidf_accuracies = []

    for n in components_list:
        X_train_red, X_test_red, var_ratio = apply_svd(
            X_train_tfidf, X_test_tfidf, n
        )

        acc = evaluate_reduction(X_train_red, X_test_red, y_train, y_test)
        total_var = np.sum(var_ratio)

        tfidf_variances.append(total_var)
        tfidf_accuracies.append(acc)

        print(f"TF-IDF (components={n}) -> Variance: {total_var:.4f}, Accuracy: {acc:.4f}")

    plot_partD_variance(
        components_list,
        tfidf_variances,
        "TF-IDF SVD Explained Variance",
        "partD_tfidf_variance"
    )

    plot_partD_performance(
        components_list,
        tfidf_accuracies,
        "TF-IDF SVD Accuracy",
        "partD_tfidf_accuracy"
    )


    # ---- BERT (PCA) ----
    bert_variances = []
    bert_accuracies = []

    for n in components_list:
        X_train_red, X_test_red, var_ratio = apply_pca(
            X_train_bert, X_test_bert, n
        )

        acc = evaluate_reduction(X_train_red, X_test_red, y_train, y_test)
        total_var = np.sum(var_ratio)

        bert_variances.append(total_var)
        bert_accuracies.append(acc)

        print(f"BERT (components={n}) -> Variance: {total_var:.4f}, Accuracy: {acc:.4f}")

    plot_partD_variance(
        components_list,
        bert_variances,
        "BERT PCA Explained Variance",
        "partD_bert_variance"
    )

    plot_partD_performance(
        components_list,
        bert_accuracies,
        "BERT PCA Accuracy",
        "partD_bert_accuracy"
    )

if __name__ == "__main__":
    main()