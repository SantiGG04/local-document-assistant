"""
Local document assistant.

Asks a question, finds the most relevant fragments in the documents folder
and sends them to a local LLM, which answers using only that context (RAG).

Usage: start the LM Studio server with a model loaded, then run "python assistant.py".
"""

import json
import os
import re

import numpy as np
import pymupdf
from docx import Document
from openai import APIConnectionError, OpenAI
from sentence_transformers import SentenceTransformer

# ============================================
# SETTINGS
# ============================================

DOCUMENTS_FOLDER = "documents"
TEXT_CACHE_PATH = "cache_fragments.json"    # Fragments + data used to check if the cache is valid
VECTOR_CACHE_PATH = "cache_embeddings.npy"  # One vector per fragment, in the same order

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
FRAGMENT_TOKENS = 120   # The model reads up to 128 tokens and uses 2 to mark start and end
OVERLAP_TOKENS = 25     # How much each fragment repeats from the previous one

MIN_SIMILARITY = 0.3    # Minimum cosine similarity to consider a fragment relevant
MAX_FRAGMENTS = 20
SHOW_FRAGMENTS = True

MAX_CONTEXT_TOKENS = 3400   # Budget for the context, to fit a 4096-token window
MAX_ANSWER_TOKENS = 400
TOKENS_PER_CHARACTER = 0.25 # Rough estimate: 1 token is about 4 characters

LLM_MODEL = "openai/gpt-oss-20b"
LM_STUDIO_URL = "http://localhost:1234/v1"

INSTRUCTIONS = (
    "Determine the language of the question based exclusively "
    "on its grammar and vocabulary. "
    "Ignore personal names, nationalities, locations and the "
    "language of the reference documents when determining "
    "the response language. "
    "Answer strictly in the language of the question. "
    "Be precise and use only the provided context. "
    "If the context does not contain a clear answer, "
    "say only that there is not enough information."
)

# ============================================
# READING FILES
# ============================================

def read_txt(path):
    """Returns the blocks of a .txt file, separated by an empty line."""
    with open(path, "r", encoding="utf-8") as file:
        return file.read().split("\n\n")

def read_docx(path):
    """Returns the blocks of a .docx file. An empty paragraph separates two blocks."""
    paragraphs = [p.text.strip() for p in Document(path).paragraphs]
    return "\n".join(paragraphs).split("\n\n")

def read_pdf(path):
    """Returns the text of each page of a PDF. Pages are split into fragments later."""
    with pymupdf.open(path) as pdf:
        return [page.get_text() for page in pdf]

READERS = {".txt": read_txt, ".docx": read_docx, ".pdf": read_pdf}

def list_files(folder):
    """Returns the names of the supported files, always in the same order."""
    return sorted(n for n in os.listdir(folder) if os.path.splitext(n)[1].lower() in READERS)

# ============================================
# SPLITTING INTO FRAGMENTS
# ============================================

def split_into_fragments(text, model):
    """
    Splits a text into fragments of up to FRAGMENT_TOKENS, without cutting words.
    Each fragment starts by repeating about OVERLAP_TOKENS from the previous one.
    """
    # Word positions let us slice the original text and keep its line breaks
    words = list(re.finditer(r"\S+", text))
    if not words:
        return []
    ids = model.tokenizer([w.group() for w in words], add_special_tokens=False)["input_ids"]
    tokens = [len(i) for i in ids]

    fragments = []
    start = 0
    while True:
        # Add words until the fragment is full
        end = start
        total = 0
        while end < len(words) and (end == start or total + tokens[end] <= FRAGMENT_TOKENS):
            total += tokens[end]
            end += 1
        fragments.append(text[words[start].start():words[end - 1].end()])
        if end == len(words):
            return fragments

        # Step back a few words so the next fragment overlaps with this one
        next_start = end
        repeated = 0
        while next_start - 1 > start and repeated + tokens[next_start - 1] <= OVERLAP_TOKENS:
            next_start -= 1
            repeated += tokens[next_start]
        start = next_start

# ============================================
# CACHE
# ============================================

def corpus_fingerprint(folder):
    """
    Data that defines whether the cache is still valid.
    A change in the files, the model or the fragment size forces a rebuild.
    """
    return {
        "files": {n: os.path.getmtime(os.path.join(folder, n)) for n in list_files(folder)},
        "model": EMBEDDING_MODEL,
        "fragment_tokens": FRAGMENT_TOKENS,
        "overlap_tokens": OVERLAP_TOKENS,
    }

def read_cache(fingerprint):
    """Returns (fragments, vectors) if the cache is valid. Otherwise, returns None."""
    if not (os.path.exists(TEXT_CACHE_PATH) and os.path.exists(VECTOR_CACHE_PATH)):
        return None
    try:
        with open(TEXT_CACHE_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)
        vectors = np.load(VECTOR_CACHE_PATH)
    except (OSError, ValueError) as error:
        print(f"Could not read the cache: {error}")
        return None
    if data.get("fingerprint") != fingerprint or len(data.get("fragments", [])) != len(vectors):
        return None
    return data["fragments"], vectors

def load_corpus(folder, model):
    """Returns the fragments and their vectors, from the cache when possible."""
    fingerprint = corpus_fingerprint(folder)
    cache = read_cache(fingerprint)
    if cache:
        return cache

    print("\nUpdating the cache...")
    fragments = []
    for name in list_files(folder):
        reader = READERS[os.path.splitext(name)[1].lower()]
        for block in reader(os.path.join(folder, name)):
            fragments += split_into_fragments(block, model)
    if not fragments:
        raise SystemExit(f'No readable text found in the "{folder}" folder.')

    vectors = embed(fragments, model)
    np.save(VECTOR_CACHE_PATH, vectors)
    with open(TEXT_CACHE_PATH, "w", encoding="utf-8") as file:
        json.dump({"fingerprint": fingerprint, "fragments": fragments}, file, indent=2, ensure_ascii=False)
    return fragments, vectors

# ============================================
# SEMANTIC SEARCH
# ============================================

def embed(texts, model):
    """Turns texts into vectors of length 1, so their dot product is the cosine similarity."""
    flat = [t.replace("\n", " ") for t in texts]
    return model.encode(flat, normalize_embeddings=True, convert_to_numpy=True)

def search(question, vectors, model):
    """Returns the indexes of the relevant fragments, from most to least similar."""
    similarities = vectors @ embed([question], model)[0]
    ranked = np.argsort(-similarities)
    return [int(i) for i in ranked if similarities[i] >= MIN_SIMILARITY]

def estimate_tokens(text):
    return int(len(text) * TOKENS_PER_CHARACTER)

def select_for_context(indexes, fragments):
    """Adds fragments by relevance until it reaches the fragment limit or the token budget."""
    selected = []
    tokens = 0
    for i in indexes[:MAX_FRAGMENTS]:
        cost = estimate_tokens(fragments[i] + "\n\n")
        if tokens + cost > MAX_CONTEXT_TOKENS:
            break
        selected.append(i)
        tokens += cost
    return selected

# ============================================
# LOCAL LLM
# ============================================

def ask_llm(question, context):
    """Sends the instructions (system) and the data (user) as separate messages."""
    client = OpenAI(base_url=LM_STUDIO_URL, api_key="not-needed")  # LM Studio ignores the key
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": f"Context:\n\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0.0,  # More stable answers. It does not prevent hallucinations
        max_tokens=MAX_ANSWER_TOKENS,
    )
    return response.choices[0].message.content

# ============================================
# MAIN
# ============================================

def main():
    model = SentenceTransformer(EMBEDDING_MODEL)
    fragments, vectors = load_corpus(DOCUMENTS_FOLDER, model)

    while True:
        question = input("\nWhat do you want to ask? Say 'exit' to quit: ")
        if question.strip().lower() == "exit":
            break
        selected = select_for_context(search(question, vectors, model), fragments)
        if not selected:
            print("\nNo relevant information was found for your question.")
            continue

        if SHOW_FRAGMENTS:
            print("\nFragments used to generate the answer:\n")
            for i in selected:
                print(f"- Fragment {i + 1}:\n{fragments[i]}\n")

        context = "\n\n".join(fragments[i] for i in selected)
        try:
            answer = ask_llm(question, context)
        except APIConnectionError:
            raise SystemExit(f"Could not reach LM Studio at {LM_STUDIO_URL}. Is the server running?")
        print("\nAnswer:")
        print(answer or "The model returned an empty answer. Try a higher MAX_ANSWER_TOKENS.")

if __name__ == "__main__":
    main()
