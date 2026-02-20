import os
import pickle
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


class InvertedIndex:
    def __init__(self):
        self.index = {}  # token -> set of document IDs
        self.docmap = {}  # document ID -> document object

    def __add_document(self, doc_id, text):
        tokens = tokenize(format_text(text))
        for token in tokens:
            if token not in self.index:
                self.index[token] = set()
            self.index[token].add(doc_id)

    def get_documents(self, term):
        term = format_text(term)
        # Tokenize also stems, but since we assume term is a single word, 
        # let's just use stem_tokens on the single word.
        stemmed_term = stem_tokens([term])[0]
        doc_ids = self.index.get(stemmed_term, set())
        return sorted(doc_ids)

    def build(self, documents):
        for doc in documents:
            doc_id = doc['id']
            self.docmap[doc_id] = doc
            combined_text = f"{doc['title']} {doc['description']}"
            self.__add_document(doc_id, combined_text)

    def save(self, index_path='cache/index.pkl', docmap_path='cache/docmap.pkl'):
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        os.makedirs(os.path.dirname(docmap_path), exist_ok=True)
        with open(index_path, 'wb') as f:
            pickle.dump(self.index, f)
        with open(docmap_path, 'wb') as f:
            pickle.dump(self.docmap, f)

    def load(self, index_path='cache/index.pkl', docmap_path='cache/docmap.pkl'):
        if not os.path.exists(index_path) or not os.path.exists(docmap_path):
            raise FileNotFoundError("Index or docmap file not found. Please run 'build' first.")
        with open(index_path, 'rb') as f:
            self.index = pickle.load(f)
        with open(docmap_path, 'rb') as f:
            self.docmap = pickle.load(f)