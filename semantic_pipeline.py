"""
Module 6 Week B — Integration: NER + Embeddings Semantic Pipeline

Build an end-to-end NLP pipeline that combines named entity recognition
(Week A) with embedding-based semantic search (Week B) on a climate
article corpus.
"""

import numpy as np
import pandas as pd
import spacy


def load_and_preprocess(filepath):
    """Load the climate articles dataset and prepare texts for processing."""
    df = pd.read_csv(filepath)

    # Make sure the required text column exists
    if "text" not in df.columns:
        raise ValueError("Dataset must contain a 'text' column.")

    # Drop rows with missing text
    df = df.dropna(subset=["text"]).copy()

    # Clean text: convert to string, strip spaces, remove empty texts
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""].copy()

    # Optional but recommended: keep English rows only if language column exists
    if "language" in df.columns:
        df = df[df["language"].astype(str).str.lower().isin(["en", "english"])].copy()

    # Reset index so text_index matches position in the list
    df = df.reset_index(drop=True)

    return df


def run_ner(texts):
    """Run named entity recognition on a list of texts using spaCy."""
    nlp = spacy.load("en_core_web_sm")

    rows = []

    for text_index, text in enumerate(texts):
        doc = nlp(text)

        for ent in doc.ents:
            rows.append(
                {
                    "text_index": text_index,
                    "entity_text": ent.text,
                    "entity_label": ent.label_,
                }
            )

    return pd.DataFrame(rows, columns=["text_index", "entity_text", "entity_label"])


def compute_embeddings(texts, tokenizer, model):
    """Compute DistilBERT embeddings for a list of texts."""
    import torch

    embeddings = []

    for text in texts:
        # Convert text into tokens that DistilBERT understands
        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )

        # No training here, only inference
        with torch.no_grad():
            outputs = model(**inputs)

        # outputs.last_hidden_state shape:
        # (batch_size, sequence_length, hidden_size)
        hidden_states = outputs.last_hidden_state

        # Mean pooling over the sequence dimension
        sentence_embedding = hidden_states.mean(dim=1).squeeze().numpy()

        embeddings.append(sentence_embedding)

    return np.vstack(embeddings)


def semantic_search(query, corpus_embeddings, corpus_texts, top_k=5):
    """Find the top-k most similar texts to the query using cosine similarity."""
    query = np.asarray(query)

    # Cosine similarity = dot(a,b) / (norm(a) * norm(b))
    query_norm = np.linalg.norm(query)
    corpus_norms = np.linalg.norm(corpus_embeddings, axis=1)

    similarities = np.dot(corpus_embeddings, query) / (corpus_norms * query_norm + 1e-8)

    # Sort indices by highest similarity
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for idx in top_indices:
        results.append((corpus_texts[idx], float(similarities[idx])))

    return results


def enrich_with_entities(search_results, entity_df, corpus_texts):
    """Enrich semantic search results with NER entities."""
    enriched_results = []

    for text, score in search_results:
        # Map result text back to its original index
        text_index = corpus_texts.index(text)

        matching_entities = entity_df[entity_df["text_index"] == text_index]

        entities = [
            {"text": row["entity_text"], "label": row["entity_label"]}
            for _, row in matching_entities.iterrows()
        ]

        enriched_results.append(
            {
                "text": text,
                "similarity": float(score),
                "entities": entities,
            }
        )

    return enriched_results


def demonstrate_pipeline(corpus_df, entity_df, embeddings, queries, tokenizer, model):
    """Run the full pipeline demonstration on example queries."""
    results_by_query = {}

    corpus_texts = corpus_df["text"].tolist()

    for query in queries:
        # Convert the query into an embedding
        query_embedding = compute_embeddings([query], tokenizer, model)[0]

        # Find top similar documents
        search_results = semantic_search(
            query_embedding,
            embeddings,
            corpus_texts,
            top_k=5,
        )

        # Add entities to each result
        enriched_results = enrich_with_entities(
            search_results,
            entity_df,
            corpus_texts,
        )

        results_by_query[query] = enriched_results

    return results_by_query


if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModel

    # Load and preprocess
    df = load_and_preprocess("data/climate_articles.csv")

    if df is not None:
        texts = df["text"].tolist()
        print(f"Loaded {len(texts)} texts")

    # NER
    entities = run_ner(texts)

    if entities is not None:
        print(f"Extracted {len(entities)} entities")

    # Embeddings
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()

    embs = compute_embeddings(texts, tokenizer, model)

    if embs is not None:
        print(f"Embedding matrix shape: {embs.shape}")

    # Demo queries
    with open("data/example_queries.txt") as f:
        queries = [line.strip() for line in f if line.strip()]

    if embs is not None and entities is not None:
        results = demonstrate_pipeline(
            df,
            entities,
            embs,
            queries,
            tokenizer,
            model,
        )

        if results:
            for q, enriched in results.items():
                print(f"\nQuery: {q}")

                for r in enriched[:3]:
                    print(f" Score: {r['similarity']:.4f}")
                    print(f" Text: {r['text'][:100]}...")
                    print(f" Entities: {r['entities'][:5]}")