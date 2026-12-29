# Local Document Assistant

Ask questions about your own PDF, DOCX and TXT files. Everything runs on your computer: the search uses a multilingual embedding model, and the answers come from a local LLM in LM Studio.

I built this project to learn how semantic search and RAG (retrieval-augmented generation) work.

## How it works

1. Reads the files in the `documents` folder.
2. Splits them into short, overlapping fragments.
3. Turns each fragment into an embedding and stores the result in a cache.
4. Compares your question with every fragment, using cosine similarity.
5. Sends the most relevant fragments to the local LLM, within a token budget.
6. Shows the fragments used and the answer, so you can check the source.

## Try it

You need Python 3.10 or later and [LM Studio](https://lmstudio.ai).

1. In LM Studio, download `openai/gpt-oss-20b`, load it and start the local server. To use another model, change `LLM_MODEL` in `assistant.py`.
2. Install the dependencies and run the assistant:

```
pip install -r requirements.txt
python assistant.py
```

The first run downloads the embedding model, so it needs an internet connection.

The `documents` folder includes a sample file about me. Some questions to try:

- What does Santiago do at Globant?
- ¿Qué hizo Santiago en Sneaky Pirates?
- Does Santiago have experience with Unreal Engine? *(The file does not say.)*

To use your own documents, add them to the same folder. Git ignores them.

## What I learned: the basics

- **Long fragments break the search.** The embedding model reads up to 128 tokens and silently drops the rest. In an early version, a PDF page could be a single fragment, so only its beginning was searchable. Fragments are now measured with the model's own tokenizer.
- **Context has a limit.** Sending every relevant fragment went over the LLM's 4096-token window and caused errors. The assistant now adds fragments by relevance until it reaches a budget.
- **Temperature 0 does not prevent hallucinations.** Clear instructions help, but answers still need checking. That is why the assistant shows its sources.

## What I learned: a name changed the answer's language

The assistant answered some English questions in Spanish. To find out why,
I kept the question and the context the same and changed only the name:

| Name in the question | Answer language |
|---|---|
| Santiago | Spanish |
| John | English |
| Hiroshi | Japanese |

In this small test, the model chose the language based on the person's name.
I changed the instructions to use only the question's grammar and vocabulary,
and to ignore names, nationalities and locations. All three then answered in English.

## What I learned: a stricter search can lose answers

I tested two values for `MIN_SIMILARITY`. With 0.4, the assistant sent fewer
fragments to the LLM, but it missed *MacWire* when I asked which games I made
with Unity. With 0.3, it found both games, so I kept that value.
It works for the sample file, other documents may need a different one.

## Limitations

- It does not remember previous questions.
- The search compares meaning, not exact words, so a specific term like "Unity" can rank low.
- It does not read scanned PDFs or text inside images.
- It does not read tables in DOCX files.
- The similarity threshold and the token estimate are approximate.
- There is no formal evaluation of answer quality yet.

## How it was made

I built it in 2025 through 15 iterations with an AI chat: I ran each version, reported the errors and decided what to change. In 2026 I used Claude to review it, which led to shorter fragments, the embedding cache and a cleaner structure.
I then tested it with a fixed set of questions, chose the similarity threshold and wrote the question loop, with AI guidance. ChatGPT helped me find the name and language problem.