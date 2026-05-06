import numpy as np


def uniform_prefs(n: int, rng: np.random.Generator) -> np.ndarray:
    base = np.tile(np.arange(n), (n, 1))
    rng.permuted(base, axis=1, out=base)
    return base


def _popularity_list(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    u = rng.random(weights.shape[0])
    keys = -np.log(u) / weights
    return np.argsort(keys)


def popularity_prefs(
    n: int,
    weights: np.ndarray,
    rng: np.random.Generator,
    permute_assignment: bool = True,
) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    assert weights.shape == (n,)
    if permute_assignment:
        perm = rng.permutation(n)
        agent_weight = weights[perm]   # agent_weight[j] = popularity of agent j
    else:
        agent_weight = weights.copy()

    prefs = np.empty((n, n), dtype=np.int64)
    for i in range(n):
        prefs[i] = _popularity_list(agent_weight, rng)
    return prefs


def make_geometric_weights(n: int, ratio: float = 2.0) -> np.ndarray:
    return np.array([ratio ** i for i in range(n)], dtype=np.float64)


def make_linear_weights(n: int) -> np.ndarray:
    return np.arange(1, n + 1, dtype=np.float64)


def make_uniform_weights(n: int) -> np.ndarray:
    return np.ones(n, dtype=np.float64)


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    n = 4
    w = make_geometric_weights(n, ratio=4.0)
    print("geometric weights:", w)
    print("sample popularity prefs:\n", popularity_prefs(n, w, rng))
    print("sample uniform prefs:\n", uniform_prefs(n, rng))
