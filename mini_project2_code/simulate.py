import os
import time

import numpy as np
import matplotlib.pyplot as plt

from da import gale_shapley, doctor_ranks_of_match, hospital_ranks_of_match
from preferences import (
    uniform_prefs,
    popularity_prefs,
    make_uniform_weights,
    make_linear_weights,
    make_geometric_weights,
)


FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def run_one(prefs_fn, n, rng):
    dp = prefs_fn(n, rng)
    hp = prefs_fn(n, rng)
    md, mh, props = gale_shapley(dp, hp)
    dr = doctor_ranks_of_match(dp, md)
    hr = hospital_ranks_of_match(hp, mh)
    return props, dr.mean(), hr.mean(), dr, hr


def average_over_runs(prefs_fn, n, runs, rng):
    props_arr = np.empty(runs)
    d_avg_rank = np.empty(runs)
    h_avg_rank = np.empty(runs)
    for r in range(runs):
        props, da, ha, _, _ = run_one(prefs_fn, n, rng)
        props_arr[r] = props
        d_avg_rank[r] = da
        h_avg_rank[r] = ha
    return props_arr, d_avg_rank, h_avg_rank

def uniform_factory():
    def f(n, rng):
        return uniform_prefs(n, rng)
    return f


def popularity_factory(weight_fn):
    def f(n, rng):
        w = weight_fn(n)
        return popularity_prefs(n, w, rng)
    return f

def s_grade_plots():
    rng = np.random.default_rng(42)
    n_values = [50, 100, 200, 400, 800]
    runs_per_n = 5
    f_unif = uniform_factory()

    print(f"[S] avg proposals & rank vs n, runs/n = {runs_per_n}, n = {n_values}")
    avg_props, std_props = [], []
    avg_d_rank, avg_h_rank = [], []
    for n in n_values:
        t0 = time.time()
        p, d, h = average_over_runs(f_unif, n, runs_per_n, rng)
        print(f"  n={n:5d}  avg props={p.mean():.1f}  d-rank={d.mean():.3f}  "
              f"h-rank={h.mean():.3f}  ({time.time()-t0:.1f}s)")
        avg_props.append(p.mean()); std_props.append(p.std())
        avg_d_rank.append(d.mean()); avg_h_rank.append(h.mean())

    avg_props = np.array(avg_props); std_props = np.array(std_props)
    avg_d_rank = np.array(avg_d_rank); avg_h_rank = np.array(avg_h_rank)

    # Q1
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(n_values, avg_props, yerr=std_props, fmt="o-", capsize=3,
                label="empirical average", color="C0")
    n_dense = np.linspace(min(n_values), max(n_values), 200)
    ax.plot(n_dense, n_dense * np.log(n_dense), "--", color="gray",
            label=r"$n \log n$ reference")
    ax.set_xlabel("n"); ax.set_ylabel("average total proposals")
    ax.set_title("Doctor-proposing DA: average #proposals vs n (uniform)")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_uniform_proposals_vs_n.png"), dpi=140)
    plt.close(fig)

    # Q3
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(n_values, avg_d_rank, "o-", label="avg doctor rank of match", color="C0")
    ax.plot(n_values, avg_h_rank, "s-", label="avg hospital rank of match", color="C3")
    ax.plot(n_dense, np.log(n_dense), "--", color="C0", alpha=0.5,
            label=r"$\log n$")
    ax.plot(n_dense, n_dense / np.log(n_dense), "--", color="C3", alpha=0.5,
            label=r"$n / \log n$")
    ax.set_xlabel("n"); ax.set_ylabel("average rank of partner")
    ax.set_title("Average rank of partner vs n (uniform)")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_uniform_avg_rank_vs_n.png"), dpi=140)
    plt.close(fig)

    # Q2
    n_fixed = 500
    runs_fixed = 300
    print(f"[S] proposals distribution: n={n_fixed}, runs={runs_fixed}")
    props_dist = np.empty(runs_fixed)
    for r in range(runs_fixed):
        props, _, _, _, _ = run_one(f_unif, n_fixed, rng)
        props_dist[r] = props
    print(f"  mean={props_dist.mean():.1f}  std={props_dist.std():.1f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(props_dist, bins=30, color="C0", alpha=0.8, edgecolor="black")
    ax.axvline(props_dist.mean(), color="red", linestyle="--",
               label=f"mean = {props_dist.mean():.0f}")
    ax.axvline(n_fixed * np.log(n_fixed), color="gray", linestyle=":",
               label=f"n log n = {n_fixed*np.log(n_fixed):.0f}")
    ax.set_xlabel("total #proposals"); ax.set_ylabel("count")
    ax.set_title(f"Distribution of total proposals (uniform, n={n_fixed}, "
                 f"{runs_fixed} runs)")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_uniform_proposals_distribution.png"), dpi=140)
    plt.close(fig)

    # Q4 
    print(f"[S] rank histograms: n={n_fixed}, runs={runs_fixed//3}")
    runs_hist = runs_fixed // 3
    d_ranks_all = []; h_ranks_all = []
    for r in range(runs_hist):
        _, _, _, dr, hr = run_one(f_unif, n_fixed, rng)
        d_ranks_all.append(dr); h_ranks_all.append(hr)
    d_ranks_all = np.concatenate(d_ranks_all)
    h_ranks_all = np.concatenate(h_ranks_all)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    bins = np.linspace(1, n_fixed, 41)
    axes[0].hist(d_ranks_all, bins=bins, color="C0", alpha=0.8, edgecolor="black")
    axes[0].set_title(f"Doctor rank of match (n={n_fixed})")
    axes[0].set_xlabel("rank"); axes[0].set_ylabel("count")
    axes[0].axvline(d_ranks_all.mean(), color="red", linestyle="--",
                    label=f"mean = {d_ranks_all.mean():.2f}")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].hist(h_ranks_all, bins=bins, color="C3", alpha=0.8, edgecolor="black")
    axes[1].set_title(f"Hospital rank of match (n={n_fixed})")
    axes[1].set_xlabel("rank"); axes[1].set_ylabel("count")
    axes[1].axvline(h_ranks_all.mean(), color="red", linestyle="--",
                    label=f"mean = {h_ranks_all.mean():.2f}")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    fig.suptitle(f"Rank distributions, doctor-proposing DA, uniform "
                 f"(over {runs_hist} runs)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_uniform_rank_histograms.png"), dpi=140)
    plt.close(fig)


WEIGHT_REGIMES = [
    ("uniform (a_i = 1)", make_uniform_weights),
    ("linear (a_i = i)", make_linear_weights),
    ("geometric r=1.5", lambda n: make_geometric_weights(n, ratio=1.5)),
    ("geometric r=2",   lambda n: make_geometric_weights(n, ratio=2.0)),
]


def e_grade_plots():
    rng = np.random.default_rng(123)
    n_values = [50, 100, 200, 400, 800]
    runs_per_n = 5

    print(f"[E] popularity sweep, n = {n_values}, runs/n = {runs_per_n}")
    results = {}                               
    for name, w_fn in WEIGHT_REGIMES:
        avg_props, avg_d, avg_h = [], [], []
        std_props = []
        for n in n_values:
            t0 = time.time()
            f = popularity_factory(w_fn)
            p, d, h = average_over_runs(f, n, runs_per_n, rng)
            avg_props.append(p.mean()); std_props.append(p.std())
            avg_d.append(d.mean()); avg_h.append(h.mean())
            print(f"  {name:<20s} n={n:5d}  props={p.mean():8.1f}  "
                  f"d-rank={d.mean():.3f}  h-rank={h.mean():.3f}  "
                  f"({time.time()-t0:.1f}s)")
        results[name] = dict(
            avg_props=np.array(avg_props), std_props=np.array(std_props),
            avg_d=np.array(avg_d), avg_h=np.array(avg_h),
        )

    n_dense = np.linspace(min(n_values), max(n_values), 200)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, _ in WEIGHT_REGIMES:
        r = results[name]
        ax.errorbar(n_values, r["avg_props"], yerr=r["std_props"],
                    fmt="o-", capsize=3, label=name)
    ax.plot(n_dense, n_dense * np.log(n_dense), "--", color="gray",
            label=r"$n \log n$ reference")
    ax.set_xlabel("n"); ax.set_ylabel("average total proposals")
    ax.set_title("Average #proposals vs n, popularity model")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_popularity_proposals_vs_n.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, _ in WEIGHT_REGIMES:
        r = results[name]
        axes[0].plot(n_values, r["avg_d"], "o-", label=name)
        axes[1].plot(n_values, r["avg_h"], "s-", label=name)
    axes[0].plot(n_dense, np.log(n_dense), "--", color="gray", label=r"$\log n$")
    axes[1].plot(n_dense, n_dense / np.log(n_dense), "--", color="gray",
                 label=r"$n / \log n$")
    axes[0].set_xlabel("n"); axes[0].set_ylabel("avg doctor rank of match")
    axes[0].set_title("Doctor side"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel("n"); axes[1].set_ylabel("avg hospital rank of match")
    axes[1].set_title("Hospital side"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    fig.suptitle("Average rank of partner vs n, popularity model")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_popularity_avg_rank_vs_n.png"), dpi=140)
    plt.close(fig)

    n_fixed = 500
    runs_fixed = 200
    print(f"[E] proposals distribution: n={n_fixed}, runs={runs_fixed}")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes = axes.flatten()
    colors = ["C0", "C1", "C2", "C3"]
    for i, (name, w_fn) in enumerate(WEIGHT_REGIMES):
        f = popularity_factory(w_fn)
        props = np.empty(runs_fixed)
        for r in range(runs_fixed):
            props[r], _, _, _, _ = run_one(f, n_fixed, rng)
        print(f"  {name:<20s} mean={props.mean():.1f}  std={props.std():.1f}")
        axes[i].hist(props, bins=30, color=colors[i], alpha=0.8, edgecolor="black")
        axes[i].axvline(props.mean(), color="red", linestyle="--",
                        label=f"mean = {props.mean():.0f}")
        axes[i].set_title(f"{name}  (std = {props.std():.0f})")
        axes[i].set_xlabel("total #proposals"); axes[i].set_ylabel("count")
        axes[i].legend(); axes[i].grid(True, alpha=0.3)
    fig.suptitle(f"Distribution of total proposals, popularity model "
                 f"(n={n_fixed}, {runs_fixed} runs/regime)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_popularity_proposals_distribution.png"),
                dpi=140)
    plt.close(fig)

    print(f"[E] rank histograms: n={n_fixed}")
    runs_hist = 60
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
    bins = np.linspace(1, n_fixed, 41)
    for col, (name, w_fn) in enumerate(WEIGHT_REGIMES):
        f = popularity_factory(w_fn)
        d_ranks_all = []; h_ranks_all = []
        for r in range(runs_hist):
            _, _, _, dr, hr = run_one(f, n_fixed, rng)
            d_ranks_all.append(dr); h_ranks_all.append(hr)
        d_ranks_all = np.concatenate(d_ranks_all)
        h_ranks_all = np.concatenate(h_ranks_all)

        axes[0, col].hist(d_ranks_all, bins=bins, color="C0", alpha=0.8,
                          edgecolor="black")
        axes[0, col].axvline(d_ranks_all.mean(), color="red", linestyle="--",
                             label=f"mean={d_ranks_all.mean():.1f}")
        axes[0, col].set_title(f"Doctors: {name}")
        axes[0, col].legend(); axes[0, col].grid(True, alpha=0.3)
        axes[1, col].hist(h_ranks_all, bins=bins, color="C3", alpha=0.8,
                          edgecolor="black")
        axes[1, col].axvline(h_ranks_all.mean(), color="red", linestyle="--",
                             label=f"mean={h_ranks_all.mean():.1f}")
        axes[1, col].set_title(f"Hospitals: {name}")
        axes[1, col].set_xlabel("rank")
        axes[1, col].legend(); axes[1, col].grid(True, alpha=0.3)
    axes[0, 0].set_ylabel("count (doctors)")
    axes[1, 0].set_ylabel("count (hospitals)")
    fig.suptitle(f"Rank distributions, popularity model (n={n_fixed}, "
                 f"{runs_hist} runs/regime)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_popularity_rank_histograms.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    s_grade_plots()
    e_grade_plots()
    print("Done. Figures in:", FIG_DIR)
