#!/usr/bin/env python3

import argparse
import json
import string

with open("data/stopwords.txt") as f:
    stopwords = f.read().splitlines()


def format_text(text: str) -> str:
    # remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # make everything lowercase
    text = text.lower()
    return text


def tokenize(text: str) -> list[str]:
    tokens = []
    for token in text.split():
        if token and token not in stopwords:
            tokens.append(token)
    return tokens


def match_tokens(query_tokens: list[str], text_tokens: list[str]) -> bool:
    for query_token in query_tokens:
        for text_token in text_tokens:
            if query_token in text_token:
                return True
    return False


def main() -> None:
    movies = json.load(open("data/movies.json"))["movies"]
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    args = parser.parse_args()

    match args.command:
        case "search":
            print(f"Searching for: {args.query}")
            movies_res = []
            for i, movie in enumerate(movies):
                if match_tokens(
                    tokenize(format_text(args.query)),
                    tokenize(format_text(movie["title"])),
                ):
                    movies_res.append(movie)
            for i, movie in enumerate(movies_res[:5]):
                print(f"{i + 1}. {movie['title']}")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
