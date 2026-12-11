EMBED_MODEL = "all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# Character-based chunking keeps nearby headings, paragraphs, and lists together.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 180
TOP_K = 8
MIN_SIMILARITY = 0.35
# Cross-encoder scores are uncalibrated logits; relevant passages can be negative.
MIN_RERANK_SCORE = -10.0
MIN_KEYWORD_OVERLAP = 0.3
