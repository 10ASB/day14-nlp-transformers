"""Small synthetic TF-IDF example. Run python lab.py with scikit-learn."""
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

texts = ["win cash now", "claim free prize", "free cash reward",
         "meeting at noon", "project meeting today", "send project report"]
model = make_pipeline(TfidfVectorizer(), MultinomialNB()).fit(texts, [1,1,1,0,0,0])


def classify(messages):
    """Return 1 for spam, 0 for ordinary messages and None for ties or no known terms."""
    if isinstance(messages, (str, bytes)):
        raise TypeError("Pass a collection of messages, e.g. [text]")
    messages = list(messages)
    if not messages:
        return []
    features = model[0].transform(messages)
    # A tied posterior has no evidence favoring either class.
    import numpy as np
    scores = model[1].predict_log_proba(features)
    predictions = model[1].classes_[scores.argmax(axis=1)]
    tied = np.isclose(scores[:, 0], scores[:, 1], rtol=0, atol=1e-12)
    return [int(label) if count and not tie else None
            for label, count, tie in zip(predictions, features.getnnz(axis=1), tied)]


if __name__ == '__main__':
    result = classify(["free prize", "project report", "", "!!!", "galaxy"])
    assert result == [1, 0, None, None, None]
    assert classify([]) == []
    print(result)
    assert classify(iter([])) == []
    assert classify(iter(["free prize", "unknown"])) == [1, None]
    assert classify(["win report", "cash project"]) == [None, None]
