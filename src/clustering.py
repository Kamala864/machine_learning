from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
from scipy.optimize import linear_sum_assignment

from features import build_features, CLUSTER

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
SEED = 84
K = 6

# names picked after looking at the biggest jobs in each cluster (1 = least exposed)
CLUSTER_NAMES = {
    1: "Skilled trades and transport",
    2: "Service and manual work",
    3: "Care, teaching and public service",
    4: "Managers and supervisors",
    5: "Technical and computing",
    6: "Office, sales and customer service",
}
FCM_M = 1.5
FCM_STARTS = 20
COLORS = ["#2a78d6", "#1baf7a", "#8a5cd1", "#e0a100", "#52514e", "#eb6834"]


def load_cluster_data():
    all_jobs = build_features()
    kept_jobs = all_jobs.dropna(subset=CLUSTER).copy()
    print(f"Occupations used for clustering: {len(kept_jobs)} of {len(all_jobs)}")
    return kept_jobs



# z-score each feature so they all count the same in the distance
def standardize(kept_jobs):
    raw = kept_jobs[CLUSTER]
    scaled = (raw - raw.mean()) / raw.std(ddof=0)
    return scaled.values


# try k = 2 to 10 
def compare_k(scaled, k_values):
    results = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED)
        labels = km.fit_predict(scaled)
        results.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(scaled, labels),
            "davies_bouldin": davies_bouldin_score(scaled, labels),
            "calinski_harabasz": calinski_harabasz_score(scaled, labels),
            "smallest_cluster": np.bincount(labels).min(),
        })
    return pd.DataFrame(results)


# one small chart per score
def plot_k_scores(k_results):
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    charts = [
        ("inertia", "Inertia (elbow)", "lower is tighter"),
        ("silhouette", "Silhouette", "higher is better"),
        ("davies_bouldin", "Davies-Bouldin", "lower is better"),
        ("calinski_harabasz", "Calinski-Harabasz", "higher is better"),
    ]
    for ax, (col, title, hint) in zip(axes, charts):
        ax.plot(k_results["k"], k_results[col], marker="o", color="#2a78d6")
        ax.set_title(f"{title}\n({hint})", fontsize=10)
        ax.set_xlabel("number of clusters k")
        ax.set_xticks(k_results["k"])
        ax.grid(alpha=0.3)
    fig.suptitle("Choosing k for K-means", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "04_choose_k.png", dpi=200)
    plt.close(fig)


# final K-means with the chosen k
def fit_kmeans(scaled, k):
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED)
    labels = km.fit_predict(scaled)
    return km, labels


# renumber clusters 1..k from least to most exposed, so the numbers never change
def number_by_exposure(kept_jobs, labels):
    kept_jobs["cluster"] = labels
    by_exposure = kept_jobs.groupby("cluster")["exposure"].mean().sort_values().index
    renumber = {old: new for new, old in enumerate(by_exposure, start=1)}
    kept_jobs["cluster"] = kept_jobs["cluster"].map(renumber)
    return kept_jobs


# size, workers, wage, job zone and feature averages for each cluster
def describe_clusters(kept_jobs):
    by_cluster = kept_jobs.groupby("cluster")
    profile = by_cluster.agg(
        occupations=("soc_code", "size"),
        workers_2022=("emp_2022", "sum"),
        median_wage_2022=("wage_2022", "median"),
        job_zone=("job_zone", "mean"),
    )
    profile = profile.join(by_cluster[CLUSTER].mean())
    profile["worker_share"] = profile["workers_2022"] / profile["workers_2022"].sum()
    return profile


# which skills each PC is made of (correlation of each skill with the PC)
def pc_loadings(kept_jobs, top=3):
    skills = [col for col in kept_jobs.columns if col.startswith("skill_")]
    results = []
    for pc in CLUSTER[2:]:
        corr = kept_jobs[skills].corrwith(kept_jobs[pc]).sort_values()
        high = corr[-top:][::-1]
        low = corr[:top]
        results.append({
            "component": pc,
            "high_end": ", ".join(f"{s.replace('skill_', '')} ({r:.2f})" for s, r in high.items()),
            "low_end": ", ".join(f"{s.replace('skill_', '')} ({r:.2f})" for s, r in low.items()),
        })
    return pd.DataFrame(results)


# print the largest occupations in each cluster, that we used to name the clusters
def biggest_jobs(kept_jobs, n=5):
    for c, jobs in kept_jobs.groupby("cluster"):
        titles = jobs.nlargest(n, "emp_2022")["title"].tolist()
        print(f"\nCluster {c}:")
        for title in titles:
            print(f"  - {title}")


# bootstrap: refit on resampled jobs and compare with the original labels (ARI)
def check_stability(scaled, km, rounds=50):
    random = np.random.default_rng(SEED)
    ari_scores = []
    for i in range(rounds):
        picked = random.choice(len(scaled), size=len(scaled), replace=True)
        km_boot = KMeans(n_clusters=km.n_clusters, n_init=10, random_state=i).fit(scaled[picked])
        ari_scores.append(adjusted_rand_score(km.labels_, km_boot.predict(scaled)))
    return np.array(ari_scores)


# same stability test for the k values the scores liked
def stability_for_k(scaled, k_values, rounds=50):
    results = []
    for k in k_values:
        km, labels = fit_kmeans(scaled, k)
        ari_scores = check_stability(scaled, km, rounds)
        results.append({
            "k": k,
            "mean_ari": ari_scores.mean(),
            "lowest_ari": ari_scores.min(),
            "rounds_above_0.8": (ari_scores > 0.8).sum(),
        })
    return pd.DataFrame(results)


# silhouette per cluster, and how many jobs sit closer to another cluster
def silhouette_by_cluster(kept_jobs, scaled):
    kept_jobs["silhouette"] = silhouette_samples(scaled, kept_jobs["cluster"])
    kept_jobs["negative_silhouette"] = kept_jobs["silhouette"] < 0
    return kept_jobs.groupby("cluster").agg(
        name=("cluster_name", "first"),
        mean_silhouette=("silhouette", "mean"),
        negative_share=("negative_silhouette", "mean"),
    )


# redo K-means without exposure and see which clusters still hold together
def cluster_without_exposure(kept_jobs):
    features = [col for col in CLUSTER if col != "exposure"]
    raw = kept_jobs[features]
    scaled_no_exp = ((raw - raw.mean()) / raw.std(ddof=0)).values
    km = KMeans(n_clusters=K, n_init=20, random_state=SEED)
    kept_jobs["cluster_no_exposure"] = km.fit_predict(scaled_no_exp) + 1
    ari = adjusted_rand_score(kept_jobs["cluster"], kept_jobs["cluster_no_exposure"])
    counts = pd.crosstab(kept_jobs["cluster"], kept_jobs["cluster_no_exposure"])
    counts["kept_together"] = counts.max(axis=1) / counts.sum(axis=1)
    counts.insert(0, "name", counts.index.map(CLUSTER_NAMES))
    return ari, counts


# fuzzy c-means from scratch (u = memberships, v = centers)
def fuzzy_c_means(scaled, c, m, start, max_iter=500, tol=1e-6):
    random = np.random.default_rng(start)
    u = random.random((len(scaled), c))
    u = u / u.sum(axis=1, keepdims=True)
    for step in range(max_iter):
        um = u ** m
        v = (um.T @ scaled) / um.sum(axis=0)[:, None]
        dist = np.linalg.norm(scaled[:, None, :] - v[None, :, :], axis=2)
        dist = np.fmax(dist, 1e-10)
        ratio = (dist[:, :, None] / dist[:, None, :]) ** (2 / (m - 1))
        u_new = 1 / ratio.sum(axis=2)
        change = np.abs(u_new - u).max()
        u = u_new
        if change < tol:
            break
    um = u ** m
    v = (um.T @ scaled) / um.sum(axis=0)[:, None]
    dist = np.fmax(np.linalg.norm(scaled[:, None, :] - v[None, :, :], axis=2), 1e-10)
    objective = (um * dist ** 2).sum()
    return u, v, objective, step + 1

def closest_center_gap(v):
    gaps = np.linalg.norm(v[:, None, :] - v[None, :, :], axis=2)
    return gaps[np.triu_indices(len(v), k=1)].min()


# run FCM from many starts, keep every run's numbers and the best run
def run_fuzzy_starts(scaled, km, m, starts):
    runs = []
    best = None
    for start in range(starts):
        u, v, objective, iterations = fuzzy_c_means(scaled, km.n_clusters, m, start)
        runs.append({
            "m": m,
            "start": start,
            "objective": objective,
            "iterations": iterations,
            "closest_centers": closest_center_gap(v),
            "partition_coefficient": (u ** 2).sum(axis=1).mean(),
            "agreement_with_kmeans": adjusted_rand_score(km.labels_, u.argmax(axis=1)),
        })
        if best is None or objective < best[2]:
            best = (u, v, objective)
    return pd.DataFrame(runs), best


# compare different fuzziness values, best start for each
def compare_fuzziness(scaled, km, m_values, starts):
    every_run = []
    results = []
    for m in m_values:
        runs, best = run_fuzzy_starts(scaled, km, m, starts)
        every_run.append(runs)
        top = runs.loc[runs["objective"].idxmin()]
        results.append({
            "m": m,
            "best_objective": top["objective"],
            "worst_objective": runs["objective"].max(),
            "starts_reaching_best": (runs["objective"] <= top["objective"] * 1.0001).sum(),
            "closest_centers": top["closest_centers"],
            "partition_coefficient": top["partition_coefficient"],
            "agreement_with_kmeans": top["agreement_with_kmeans"],
        })
    return pd.DataFrame(results), pd.concat(every_run, ignore_index=True)


# pair each FCM cluster with the K-means cluster it overlaps most 
def match_fuzzy_to_kmeans(kept_jobs, u):
    fuzzy_label = u.argmax(axis=1)
    overlap = pd.crosstab(kept_jobs["cluster"], fuzzy_label).reindex(columns=range(u.shape[1]), fill_value=0)
    rows, cols = linear_sum_assignment(-overlap.values)
    return {overlap.index[r]: col for r, col in zip(rows, cols)}


# membership in each job's own cluster, borderline jobs, and where FCM disagrees
def membership_summary(kept_jobs, u):
    pairs = match_fuzzy_to_kmeans(kept_jobs, u)
    own_col = kept_jobs["cluster"].map(pairs).values
    kept_jobs["own_membership"] = u[np.arange(len(kept_jobs)), own_col]
    kept_jobs["top_membership"] = u.max(axis=1)
    kept_jobs["borderline"] = kept_jobs["top_membership"] < 0.5
    kept_jobs["fuzzy_disagrees"] = u.argmax(axis=1) != own_col
    return kept_jobs.groupby("cluster").agg(
        name=("cluster_name", "first"),
        mean_own_membership=("own_membership", "mean"),
        borderline_share=("borderline", "mean"),
        fuzzy_disagrees_share=("fuzzy_disagrees", "mean"),
    )


# worker-weighted employment change in percent-like log points
def weighted_change(jobs, change_col, weight_col):
    return 100 * np.average(jobs[change_col], weights=jobs[weight_col])


# before vs after ChatGPT for each cluster, with a paired bootstrap interval
def change_by_cluster(kept_jobs, rounds=1000):
    both = kept_jobs.dropna(subset=["d_log_emp_2016_2019", "d_log_emp_2022_2025", "emp_2016", "emp_2022"])
    random = np.random.default_rng(SEED)
    results = []
    for c, jobs in both.groupby("cluster"):
        before = weighted_change(jobs, "d_log_emp_2016_2019", "emp_2016")
        after = weighted_change(jobs, "d_log_emp_2022_2025", "emp_2022")
        boot_diffs = []
        for _ in range(rounds):
            sample = jobs.iloc[random.integers(0, len(jobs), len(jobs))]
            boot_diffs.append(weighted_change(sample, "d_log_emp_2022_2025", "emp_2022")
                              - weighted_change(sample, "d_log_emp_2016_2019", "emp_2016"))
        results.append({
            "cluster": c,
            "name": jobs["cluster_name"].iloc[0],
            "occupations": len(jobs),
            "exposure": jobs["exposure"].mean(),
            "change_2016_2019": before,
            "change_2022_2025": after,
            "difference": after - before,
            "ci_low": np.percentile(boot_diffs, 2.5),
            "ci_high": np.percentile(boot_diffs, 97.5),
            "share_grew_2022_2025": (jobs["d_log_emp_2022_2025"] > 0).mean(),
        })
    return pd.DataFrame(results).set_index("cluster")


# sskills on the left, wage vs exposure on the right
def plot_clusters(kept_jobs):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    views = [
        (CLUSTER[2], CLUSTER[3], "skill PC1 (low = hands-on, high = thinking and judgment)", "skill PC2 (low = equipment and troubleshooting work)"),
        (CLUSTER[1], CLUSTER[0], "log median wage 2022", "AI exposure"),
    ]
    for ax, (x, y, x_label, y_label) in zip(axes, views):
        for c, color in zip(sorted(CLUSTER_NAMES), COLORS):
            jobs = kept_jobs[kept_jobs["cluster"] == c]
            ax.scatter(jobs[x], jobs[y], s=14, alpha=0.7, color=color, label=f"{c}. {CLUSTER_NAMES[c]}")
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Six job types found by K-means (k = 6)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "04_clusters.png", dpi=200)
    plt.close(fig)


# before/after dots per cluster, and the difference with its interval
def plot_employment_change(changes):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.3, 1]})
    y_pos = np.arange(len(changes))[::-1]
    labels = [f"{c}. {name} (exp {exp:.2f})" for c, name, exp in zip(changes.index, changes["name"], changes["exposure"])]
    axes[0].scatter(changes["change_2016_2019"], y_pos, color="#2a78d6", s=60, label="2016-19 (before ChatGPT)", zorder=3)
    axes[0].scatter(changes["change_2022_2025"], y_pos, color="#eb6834", s=60, label="2022-25 (after ChatGPT)", zorder=3)
    axes[0].hlines(y_pos, changes["change_2016_2019"], changes["change_2022_2025"], color="#b0afa9")
    axes[0].axvline(0, color="black", lw=1)
    axes[0].set_yticks(y_pos, labels, fontsize=9)
    axes[0].set_xlabel("employment change over 3 years (log points x100, worker-weighted)")
    axes[0].legend(fontsize=9, loc="lower right")
    axes[0].grid(alpha=0.3)
    err = [changes["difference"] - changes["ci_low"], changes["ci_high"] - changes["difference"]]
    axes[1].errorbar(changes["difference"], y_pos, xerr=err, fmt="o", color="#52514e", capsize=3)
    axes[1].axvline(0, color="black", lw=1)
    axes[1].set_yticks(y_pos, [])
    axes[1].set_xlabel("after minus before, with 95% bootstrap interval")
    axes[1].grid(alpha=0.3)
    fig.suptitle("Office, sales and customer service jobs shrank in both periods; no clear change after ChatGPT", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "04_employment_change.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    # data
    kept_jobs = load_cluster_data()
    scaled = standardize(kept_jobs)

    # choose k
    k_results = compare_k(scaled, range(2, 11))
    print(k_results.round(3).to_string(index=False))
    k_results.to_csv(TABLES / "clustering_choose_k.csv", index=False)
    plot_k_scores(k_results)

    # final K-means and cluster profiles
    km, labels = fit_kmeans(scaled, K)
    kept_jobs = number_by_exposure(kept_jobs, labels)
    kept_jobs["cluster_name"] = kept_jobs["cluster"].map(CLUSTER_NAMES)

    profile = describe_clusters(kept_jobs)
    profile.insert(0, "name", profile.index.map(CLUSTER_NAMES))
    print(profile.round(2).to_string())
    profile.to_csv(TABLES / "clustering_profile.csv")
    biggest_jobs(kept_jobs)

    loadings = pc_loadings(kept_jobs)
    print("\nSkills most tied to each PC (correlation):")
    print(loadings.to_string(index=False))
    loadings.to_csv(TABLES / "clustering_pc_loadings.csv", index=False)

    # stability of the final model
    stability = check_stability(scaled, km)
    print(f"\nStability over {len(stability)} resamples (adjusted Rand index, 1 = identical clusters):")
    print(f"mean {stability.mean():.3f}, lowest {stability.min():.3f}, "
          f"above 0.8 in {(stability > 0.8).sum()} of {len(stability)}")
    pd.DataFrame({"round": range(1, len(stability) + 1), "adjusted_rand": stability}).to_csv(
        TABLES / "clustering_stability.csv", index=False)

    # fuzzy c-means
    fuzziness, fuzzy_runs = compare_fuzziness(scaled, km, [2.0, 1.7, 1.5, 1.3], FCM_STARTS)
    print(f"\nFuzzy C-means, best of {FCM_STARTS} starts for each fuzziness m:")
    print(fuzziness.round(3).to_string(index=False))
    fuzziness.to_csv(TABLES / "clustering_fuzziness.csv", index=False)
    fuzzy_runs.to_csv(TABLES / "clustering_fuzzy_runs.csv", index=False)

    runs, (u, v, objective) = run_fuzzy_starts(scaled, km, FCM_M, FCM_STARTS)
    fuzzy_table = membership_summary(kept_jobs, u)
    print(f"\nFCM membership in each job's own K-means cluster (m = {FCM_M}, FCM clusters matched to K-means):")
    print(fuzzy_table.round(2).to_string())
    fuzzy_table.to_csv(TABLES / "clustering_fuzzy_summary.csv")

    borderline_jobs = kept_jobs[kept_jobs["borderline"]].nlargest(8, "emp_2022")
    print("\nLargest borderline jobs (no cluster above 0.5):")
    print(borderline_jobs[["title", "cluster_name", "own_membership", "top_membership"]].round(2).to_string(index=False))

    # employment change by cluster
    changes = change_by_cluster(kept_jobs)
    print("\nEmployment change by job type (worker-weighted, log points x100 over 3 years):")
    print(changes.round(2).to_string())
    changes.to_csv(TABLES / "clustering_employment_change.csv")

    # robustness checks
    k_stability = stability_for_k(scaled, [2, 6, 8])
    print("\nStability for the k values the metrics favoured:")
    print(k_stability.round(3).to_string(index=False))
    k_stability.to_csv(TABLES / "clustering_stability_by_k.csv", index=False)

    cluster_silhouette = silhouette_by_cluster(kept_jobs, scaled)
    print("\nSilhouette by cluster (higher = more distinct):")
    print(cluster_silhouette.round(3).to_string())
    cluster_silhouette.to_csv(TABLES / "clustering_silhouette_by_cluster.csv")

    ari, counts = cluster_without_exposure(kept_jobs)
    print(f"\nK-means without exposure: agreement with the original clusters (ARI) = {ari:.3f}")
    print(counts.round(2).to_string())
    counts.to_csv(TABLES / "clustering_without_exposure.csv")

    # figures
    plot_clusters(kept_jobs)
    plot_employment_change(changes)
    print("\nSaved tables to", TABLES, "and figures to", FIGURES)