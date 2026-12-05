import re
import string

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

STOPWORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()
def clean_text(text: str) -> str:
    """Same preprocessing used during training — must match exactly."""
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\d+", " ", text)
    tokens = text.split()
    tokens = [STEMMER.stem(word) for word in tokens if word not in STOPWORDS and len(word) > 1]
    return " ".join(tokens)