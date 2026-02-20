import string
from nltk.stem import PorterStemmer

stopwords = []
with open("data/stopwords.txt") as f:
    stopwords = f.read().splitlines()


def format_text(text: str) -> str:
    # remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # make everything lowercase
    text = text.lower()
    return text


def stem_tokens(tokens: list[str]) -> list[str]:
    stemmer = PorterStemmer()
    return [stemmer.stem(token) for token in tokens]

def tokenize(text: str) -> list[str]:
    tokens = []
    for token in text.split():
        if token and token not in stopwords:
            tokens.append(token)
    return stem_tokens(tokens)


def match_tokens(query_tokens: list[str], text_tokens: list[str]) -> bool:
    for query_token in query_tokens:
        for text_token in text_tokens:
            if query_token in text_token:
                return True
    return False
