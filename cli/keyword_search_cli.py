#!/usr/bin/env python3

import argparse
import json
import string
from search_utils import match_tokens, tokenize, format_text, stopwords, stem_tokens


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
