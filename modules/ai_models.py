import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer, util
    st_model = SentenceTransformer('all-MiniLM-L6-v2')
    use_st = True
except Exception:
    st_model = None
    use_st = False
    tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_features=2000)

def get_embeddings_model():
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-MiniLM-L6-v2')
        use_st = True
    except Exception:
        model = None
        use_st = False
    return model, use_st

def compute_similarity(model, use_st, proposal_text, corpus_texts):
    if use_st and model:
        query_emb = model.encode([proposal_text], convert_to_tensor=True)
        corpus_emb = model.encode(corpus_texts, convert_to_tensor=True)
        sims = util.cos_sim(query_emb, corpus_emb)[0].cpu().numpy()
    else:
        tfidf_vectorizer.fit(corpus_texts)
        query_emb = tfidf_vectorizer.transform([proposal_text])
        corpus_emb = tfidf_vectorizer.transform(corpus_texts)
        sims = cosine_similarity(query_emb, corpus_emb)[0]
    max_sim = float(np.max(sims))
    novelty_score = 1 - max_sim
    return sims, novelty_score

def technical_relevance_score(text, keywords=None):
    if keywords is None:
        keywords = ["coal", "mine", "ash", "automation", "safety", "methane", "exploration", "beneficiation"]
    text_lower = text.lower()
    hits = sum(1 for k in keywords if k in text_lower)
    score = min(1.0, hits / max(1, len(keywords)))
    return score, hits

