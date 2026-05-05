from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def get_bow(texts):
    vectorizer = CountVectorizer(
        max_features=10000,
        stop_words='english'
    )
    X = vectorizer.fit_transform(texts)
    return X, vectorizer


def get_tfidf(texts):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=10000,
        stop_words='english'
    )
    X = vectorizer.fit_transform(texts)
    return X, vectorizer