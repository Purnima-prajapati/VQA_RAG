# Visual Question Answering with RAG

Upload an image, ask a question, and get an answer that combines what an LLM **sees**
in the picture with relevant **notes retrieved from your own knowledge base**.

Built with Streamlit and the Google Gemini API.
No database and no heavy frameworks: embeddings are kept in memory with NumPy.

## How it works

1. Gemini describes the image in text (the visual context).
2. The question and that description are embedded and compared with your notes
   using cosine similarity, and the top matches are retrieved.
3. Gemini gets the image, the retrieved notes and the question, then writes the answer.

Searching with the image description as well as the question keeps retrieval
relevant to what is actually in the picture.

## Project structure

```
app.py          Streamlit interface
rag.py          chunking, embeddings, retrieval, prompts
knowledge/      .txt / .md notes used for retrieval
```

## Run locally

Get an API key at https://aistudio.google.com/apikey, then:

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # paste your key (or enter it in the app sidebar)
streamlit run app.py
```

## Adding knowledge

Put `.txt` or `.md` files in `knowledge/`, or upload them from the sidebar.

## Notes

- If a model name stops working, set `GEMINI_MODEL` or `EMBEDDING_MODEL` in `.env`.
- Never commit `.env` (it is already in `.gitignore`).
