"""Project instruction vectors and audit nearest neighbours."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def encode(prompts, encoder=None):
    if encoder:
        # Supply a local sentence-transformers directory to avoid remote model code.
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(encoder, local_files_only=True)
        return model.encode(prompts, normalize_embeddings=True).astype("float32")
    return TfidfVectorizer(ngram_range=(1,2), token_pattern=r"(?u)\b\w+\b",
                           max_features=512, dtype=np.float32).fit_transform(prompts).toarray()


def neighbors(x, gpu=False):
    if gpu:
        import cupy as cp
        from cuvs.neighbors import cagra
        data = cp.ascontiguousarray(cp.asarray(x))
        index = cagra.build(cagra.IndexParams(), data)
        _, indices = cagra.search(cagra.SearchParams(), index, data, 2)
        indices = cp.asnumpy(indices)
    else:
        from sklearn.neighbors import NearestNeighbors
        indices = NearestNeighbors(n_neighbors=2).fit(x).kneighbors(x, return_distance=False)
    # Re-score candidates exactly, even when the index was approximate.
    pairs = set()
    for i, ids in enumerate(indices):
        for j in ids:
            j = int(j)
            if 0 <= j < len(x) and i != j:
                pairs.add(tuple(sorted((i,j))))
                break
    return [(i,j,float(x[i] @ x[j])) for i,j in sorted(pairs)]


def density(x, gpu=False):
    if gpu:
        import cupy as cp
        from cuml.manifold import UMAP
        from cuml.cluster import HDBSCAN
        z = UMAP(n_neighbors=12, random_state=42, output_type="cupy").fit_transform(cp.asarray(x))
        return HDBSCAN(min_cluster_size=8, output_type="cupy").fit_predict(z).get()
    from umap import UMAP
    from sklearn.cluster import HDBSCAN
    z = UMAP(n_neighbors=12, random_state=42, n_jobs=1).fit_transform(x)
    return HDBSCAN(min_cluster_size=8).fit_predict(z)


def curate(rows, gpu=False, encoder=None):
    if len(rows) < 80:
        raise ValueError("need at least 80 distinct records for this experiment")
    x = encode([r["instruction"] for r in rows],encoder)
    labels = density(x,gpu)
    pairs = neighbors(x,gpu)
    # Keep different numbers and different answers even at high lexical similarity.
    dropped = set()
    for i,j,score in sorted(pairs,key=lambda p:-p[2]):
        if score >= .995 and rows[i]["output"] == rows[j]["output"] and not dropped.intersection([i,j]):
            dropped.add(j if rows[i]["quality"] >= rows[j]["quality"] else i)
    used = set()
    ranked = sorted(range(len(rows)), key=lambda i:-rows[i]["quality"])
    chosen = []
    for i in ranked:
        if i not in dropped and labels[i] >= 0 and labels[i] not in used:
            chosen.append(i)
            used.add(labels[i])
    chosen += [i for i in ranked if i not in dropped and i not in chosen]
    return [rows[i] for i in chosen[:48]], dict(density_clusters=len(used),
        noise=int((labels < 0).sum()), candidate_pairs=len(pairs), near_removed=len(dropped))
