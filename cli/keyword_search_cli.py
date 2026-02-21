#!/usr/bin/env python3

import argparse
import json
import string
from search_utils import match_tokens, tokenize, format_text, stopwords, stem_tokens, InvertedIndex 


def main() -> None:
    movies = json.load(open("data/movies.json"))["movies"]
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    subparsers.add_parser("build", help="Build and save the inverted index")

    tf_parser = subparsers.add_parser("tf", help="Get term frequency for a document")
    tf_parser.add_argument("doc_id", type=int, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Term to search for")
    args = parser.parse_args()

    match args.command:
        case "build":
            index = InvertedIndex()
            index.build(movies)
            index.save()

        case "search":
            index = InvertedIndex()
            try:
                index.load()
            except FileNotFoundError as e:
                print(e)
                return

            print(f"Searching for: {args.query}")
            query_tokens = tokenize(format_text(args.query))
            results = []
            seen_ids = set()
            
            for token in query_tokens:
                doc_ids = index.get_documents(token)
                for doc_id in doc_ids:
                    if doc_id not in seen_ids:
                        results.append(index.docmap[doc_id])
                        seen_ids.add(doc_id)
                    if len(results) >= 5:
                        break
                if len(results) >= 5:
                    break
            
            for i, movie in enumerate(results):
                print(f"{i + 1}. {movie['title']} (ID: {movie['id']})")

        case "tf":
            index = InvertedIndex()
            try:
                index.load()
            except FileNotFoundError as e:
                print(e)
                return

            try:
                tf = index.get_tf(args.doc_id, args.term)
                print(tf)
            except Exception as e:
                print(f"Error: {e}")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
