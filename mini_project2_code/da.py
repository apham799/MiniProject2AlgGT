
import numpy as np


def gale_shapley(doctor_prefs: np.ndarray, hospital_prefs: np.ndarray):
    n = doctor_prefs.shape[0]

    # hospital_rank[h, d] = the rank that hospital h assigns to doctor d
    # (0 = most preferred). Lets a hospital compare two doctors in O(1).
    hospital_rank = np.empty((n, n), dtype=np.int64)
    rows = np.arange(n)[:, None]
    hospital_rank[rows, hospital_prefs] = np.arange(n)[None, :]

    next_proposal = np.zeros(n, dtype=np.int64)        # index into d's pref list
    match_h2d = np.full(n, -1, dtype=np.int64)         # -1 = unmatched
    match_d2h = np.full(n, -1, dtype=np.int64)
    free_doctors = list(range(n))
    proposals = 0

    while free_doctors:
        d = free_doctors.pop()
        h = doctor_prefs[d, next_proposal[d]]
        next_proposal[d] += 1
        proposals += 1

        current = match_h2d[h]
        if current == -1:
            match_h2d[h] = d
            match_d2h[d] = h
        elif hospital_rank[h, d] < hospital_rank[h, current]:
            # h prefers d over its current partner -> swap
            match_h2d[h] = d
            match_d2h[d] = h
            match_d2h[current] = -1
            free_doctors.append(current)
        else:
            free_doctors.append(d)

    return match_d2h, match_h2d, proposals


def doctor_ranks_of_match(doctor_prefs: np.ndarray, match_d2h: np.ndarray) -> np.ndarray:
    n = doctor_prefs.shape[0]
    rank_of = np.empty((n, n), dtype=np.int64)
    rows = np.arange(n)[:, None]
    rank_of[rows, doctor_prefs] = np.arange(n)[None, :]
    return rank_of[np.arange(n), match_d2h] + 1


def hospital_ranks_of_match(hospital_prefs: np.ndarray, match_h2d: np.ndarray) -> np.ndarray:
    n = hospital_prefs.shape[0]
    rank_of = np.empty((n, n), dtype=np.int64)
    rows = np.arange(n)[:, None]
    rank_of[rows, hospital_prefs] = np.arange(n)[None, :]
    return rank_of[np.arange(n), match_h2d] + 1


if __name__ == "__main__":
    # Sanity Check
    rng = np.random.default_rng(0)
    n = 5
    dp = np.array([rng.permutation(n) for _ in range(n)])
    hp = np.array([rng.permutation(n) for _ in range(n)])
    md, mh, props = gale_shapley(dp, hp)
    assert np.all(np.sort(md) == np.arange(n))
    assert np.all(mh[md] == np.arange(n))
    print("Smoke test passed:", md, "proposals:", props)
