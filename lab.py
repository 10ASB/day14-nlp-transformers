# TF-IDF text classification baseline (synthetic examples)
# Install: pip install scikit-learn
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
texts=["win cash now","claim free prize","free cash reward","meeting at noon","project meeting today","send project report"]
model=make_pipeline(TfidfVectorizer(),MultinomialNB())
model.fit(texts,[1,1,1,0,0,0])
pred=model.predict(["free prize","project report"])
print(pred)
assert list(pred)==[1,0]
