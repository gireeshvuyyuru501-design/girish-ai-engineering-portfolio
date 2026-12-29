# cython: language_level=3
def pair_scores(const float[:, ::1] x, const long long[:, ::1] pairs):
    """Checked dot products for unit-normalized vectors."""
    cdef Py_ssize_t i, j, a, b
    cdef double score
    if pairs.shape[1] != 2:
        raise ValueError("expected pairs")
    result = []
    for i in range(pairs.shape[0]):
        a, b = pairs[i,0], pairs[i,1]
        if a < 0 or b < 0 or a >= x.shape[0] or b >= x.shape[0]:
            raise IndexError("invalid neighbour index")
        score = 0
        for j in range(x.shape[1]):
            score += x[a,j]*x[b,j]
        result.append(score)
    return result
