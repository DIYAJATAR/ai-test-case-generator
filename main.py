"""
main.py
Command-line entry point: load a requirements doc, build a searchable
index, retrieve relevant context for a feature, and generate test cases.

Usage:
    python main.py --file sample_docs/login_requirements.txt --feature "User Login"
"""

import argparse

from src.document_loader import load_document_text, chunk_text
from src.vector_store import VectorStore
from src.llm_client import generate_test_cases


def run(file_path: str, feature_name: str) -> None:
    print(f"Loading document: {file_path}")
    text = load_document_text(file_path)

    print("Chunking document...")
    chunks = chunk_text(text)
    print(f"Created {len(chunks)} chunks.")

    print("Building embedding index (local, no API calls)...")
    store = VectorStore()
    store.build(chunks)

    print(f"Retrieving context relevant to: '{feature_name}'")
    results = store.search(feature_name)
    context_chunks = [chunk for chunk, _ in results]

    print("Generating test cases with the LLM (this may take a few seconds)...\n")
    output = generate_test_cases(feature_name, context_chunks)

    print("=" * 60)
    print(f"GENERATED TEST CASES — {feature_name}")
    print("=" * 60)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI-powered test case generator (RAG)")
    parser.add_argument("--file", required=True, help="Path to requirements .txt or .pdf file")
    parser.add_argument("--feature", required=True, help="Feature name to generate test cases for")
    args = parser.parse_args()

    run(args.file, args.feature)
