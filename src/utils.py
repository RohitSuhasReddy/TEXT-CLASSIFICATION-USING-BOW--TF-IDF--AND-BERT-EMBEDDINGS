import os
import matplotlib.pyplot as plt

PLOT_DIR = "outputs/plots"


def ensure_dir():
    os.makedirs(PLOT_DIR, exist_ok=True)


# -------------------------
# Part A plots
# -------------------------
def plot_partA_metrics(acc_bow, acc_tfidf, f1_bow, f1_tfidf):
    ensure_dir()

    # Accuracy plot
    plt.figure()
    plt.bar(["BoW", "TF-IDF"], [acc_bow, acc_tfidf])
    plt.title("Part A: Accuracy Comparison")
    plt.xlabel("Feature Type")
    plt.ylabel("Accuracy")
    plt.grid(axis='y')
    plt.savefig(f"{PLOT_DIR}/partA_accuracy.png")
    plt.close()

    # F1 plot
    plt.figure()
    plt.bar(["BoW", "TF-IDF"], [f1_bow, f1_tfidf])
    plt.title("Part A: F1 Score Comparison")
    plt.xlabel("Feature Type")
    plt.ylabel("F1 Score")
    plt.grid(axis='y')
    plt.savefig(f"{PLOT_DIR}/partA_f1.png")
    plt.close()


# -------------------------
# Part B plots
# -------------------------
def plot_partB_metrics(acc_bow, acc_tfidf, acc_bert,
                       f1_bow, f1_tfidf, f1_bert):
    ensure_dir()

    # Accuracy plot
    plt.figure()
    plt.bar(["BoW", "TF-IDF", "BERT"],
            [acc_bow, acc_tfidf, acc_bert])
    plt.title("Part B: Accuracy Comparison")
    plt.xlabel("Feature Type")
    plt.ylabel("Accuracy")
    plt.grid(axis='y')
    plt.savefig(f"{PLOT_DIR}/partB_accuracy.png")
    plt.close()

    # F1 plot
    plt.figure()
    plt.bar(["BoW", "TF-IDF", "BERT"],
            [f1_bow, f1_tfidf, f1_bert])
    plt.title("Part B: F1 Score Comparison")
    plt.xlabel("Feature Type")
    plt.ylabel("F1 Score")
    plt.grid(axis='y')
    plt.savefig(f"{PLOT_DIR}/partB_f1.png")
    plt.close()

def plot_partC_metrics(results_dict, title, filename):
    ensure_dir()

    models = list(results_dict.keys())
    accuracies = [results_dict[m][0] for m in models]
    f1_scores = [results_dict[m][1] for m in models]

    # Accuracy
    plt.figure()
    plt.bar(models, accuracies)
    plt.title(f"{title} - Accuracy")
    plt.xlabel("Models")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=30)
    plt.grid(axis='y')
    plt.savefig(f"{PLOT_DIR}/{filename}_accuracy.png")
    plt.close()

    # F1
    plt.figure()
    plt.bar(models, f1_scores)
    plt.title(f"{title} - F1 Score")
    plt.xlabel("Models")
    plt.ylabel("F1 Score")
    plt.xticks(rotation=30)
    plt.grid(axis='y')
    plt.savefig(f"{PLOT_DIR}/{filename}_f1.png")
    plt.close()

def plot_partD_variance(components, variances, title, filename):
    ensure_dir()

    plt.figure()
    plt.plot(components, variances, marker='o')
    plt.title(title)
    plt.xlabel("Number of Components")
    plt.ylabel("Explained Variance")
    plt.grid()
    plt.savefig(f"{PLOT_DIR}/{filename}.png")
    plt.close()


def plot_partD_performance(components, accuracies, title, filename):
    ensure_dir()

    plt.figure()
    plt.plot(components, accuracies, marker='o')
    plt.title(title)
    plt.xlabel("Number of Components")
    plt.ylabel("Accuracy")
    plt.grid()
    plt.savefig(f"{PLOT_DIR}/{filename}.png")
    plt.close()

# -------------------------
# EDA plots
# -------------------------
def plot_class_distribution(df):
    ensure_dir()

    counts = df['label'].value_counts().sort_index()

    plt.figure()
    plt.bar(counts.index, counts.values)
    plt.title("EDA: Class Distribution")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.grid(axis='y')
    plt.savefig(f"{PLOT_DIR}/eda_class_distribution.png")
    plt.close()


def plot_text_length(df):
    ensure_dir()

    lengths = df['text'].apply(lambda x: len(str(x).split()))

    plt.figure()
    plt.hist(lengths, bins=50)
    plt.title("EDA: Text Length Distribution")
    plt.xlabel("Number of Words")
    plt.ylabel("Frequency")
    plt.savefig(f"{PLOT_DIR}/eda_text_length.png")
    plt.close()


def plot_length_by_class(df):
    ensure_dir()

    temp_df = df.copy()
    temp_df['length'] = temp_df['text'].apply(lambda x: len(str(x).split()))

    plt.figure()
    temp_df.boxplot(column='length', by='label')
    plt.title("EDA: Text Length vs Class")
    plt.suptitle("")
    plt.xlabel("Label")
    plt.ylabel("Length")
    plt.savefig(f"{PLOT_DIR}/eda_length_vs_class.png")
    plt.close()

# -------------------------
# Advanced EDA plots
# -------------------------
from collections import Counter
import re


def plot_top_words_per_class(df):
    ensure_dir()

    stop_words = set([
        "the", "and", "is", "in", "to", "of", "it", "this", "that", "a", "an"
    ])

    for label in sorted(df['label'].unique()):
        texts = df[df['label'] == label]['text']

        words = []
        for t in texts:
            t = re.sub(r'[^a-zA-Z ]', '', str(t).lower())
            words.extend(t.split())

        words = [w for w in words if w not in stop_words and len(w) > 2]

        common = Counter(words).most_common(10)
        if len(common) == 0:
            continue

        labels_, values = zip(*common)

        plt.figure()
        plt.bar(labels_, values)
        plt.title(f"EDA: Top Words (Class {label})")
        plt.xticks(rotation=30)
        plt.savefig(f"{PLOT_DIR}/eda_top_words_class_{label}.png")
        plt.close()


def plot_avg_length_per_class(df):
    ensure_dir()

    temp_df = df.copy()
    temp_df['length'] = temp_df['text'].apply(lambda x: len(str(x).split()))

    avg_lengths = temp_df.groupby('label')['length'].mean()

    plt.figure()
    plt.bar(avg_lengths.index, avg_lengths.values)
    plt.title("EDA: Average Text Length per Class")
    plt.xlabel("Label")
    plt.ylabel("Average Length")
    plt.savefig(f"{PLOT_DIR}/eda_avg_length.png")
    plt.close()