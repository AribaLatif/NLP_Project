import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Keep negations ("not", "no", "never") and emotion words ("cry") because they change the emotion.
KEEP = {"not", "no", "never", "nor", "cannot", "cry", "fire"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - KEEP
_stemmer = PorterStemmer()


def clean_text(text: str) -> str:
    """Lowercase -> remove urls/numbers/punctuation -> remove stopwords -> stemming."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [_stemmer.stem(w) for w in text.split()
              if w not in STOP_WORDS and len(w) > 1]
    return " ".join(tokens)
