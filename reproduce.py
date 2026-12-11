#!/usr/bin/env python3
"""Re-score archived, held-out 4-4-20 predictions and verify the report tables."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from scipy.stats import rankdata, spearmanr

DATA = Path(__file__).resolve().parent / "data"
AFFINITY_NAMES = ("hits", "log10_kd_mae", "spearman")


@dataclass(frozen=True)
class Estimates:
    point: np.ndarray
    draws: np.ndarray

    def __getitem__(self, index):
        return Estimates(self.point[index], self.draws[index])

    def __sub__(self, other):
        return Estimates(self.point - other.point, self.draws - other.draws)

    def mean(self, axis):
        return Estimates(self.point.mean(axis=axis), self.draws.mean(axis=axis))

    def metrics(self, names=AFFINITY_NAMES):
        limits = np.quantile(self.draws, [0.025, 0.975], axis=-1).T
        return {m: {"estimate": float(v), "ci95": interval.tolist()}
                for m, v, interval in zip(names, self.point, limits, strict=True)}


def count_hits(reference, scores, picks):
    """Rows arrive sorted by numeric tie order. Lower log10 KD binds more tightly."""
    top = (len(reference) + 9) // 10
    hits = np.argsort(reference, kind="stable")[:top]
    selected = np.argsort(scores, kind="stable")[:picks]
    return int(np.isin(selected, hits).sum())


def hit_draws(reference, scores, indices, picks):
    ref_order = np.argsort(reference[indices], axis=1, kind="stable")
    truth = np.zeros(indices.shape, dtype=bool)
    np.put_along_axis(truth, ref_order[:, :(len(reference) + 9) // 10], True, axis=1)
    selected = np.argsort(scores[indices], axis=1, kind="stable")[:, :picks]
    return np.take_along_axis(truth, selected, axis=1).sum(axis=1)


def spearman_draws(reference, scores, indices):
    def centered(values):
        ranks = rankdata(values[indices], axis=1)
        return ranks - ranks.mean(axis=1, keepdims=True)

    ref_ranks = centered(reference)
    ref_sum_sq = np.square(ref_ranks).sum(axis=1)
    draws = []
    for value in scores:
        ranks = centered(value)
        denom = np.sqrt(np.square(ranks).sum(axis=1) * ref_sum_sq)
        if np.any(denom <= 0):
            raise ValueError("Undefined Spearman in the published resampling design")
        draws.append((ranks * ref_ranks).sum(axis=1) / denom)
    return np.stack(draws)


def affinity(folds, field, design):
    condition_shape = folds[0][field].shape[:-2]
    conditions = int(np.prod(condition_shape))
    reps = design["bootstrap_replicates"]
    picks = design["holdout_picks_per_fold"]
    rng = np.random.default_rng(design["bootstrap_seed"])
    point_hits = np.zeros(conditions)
    sampled_hits = np.zeros((conditions, reps))
    references, predictions, indices, hits_by_fold = [], [], [], []
    offset = 0
    for fold in folds:
        order = np.argsort(fold["ids"])
        ref = fold["reference"][order]
        raw = fold[field][..., order]
        scores = raw.mean(axis=-2, dtype=np.float64).reshape(conditions, len(ref))
        draws = np.sort(rng.integers(len(ref), size=(reps, len(ref))), axis=1)
        fold_hits = np.array([count_hits(ref, score, picks) for score in scores])
        point_hits += fold_hits
        for i, score in enumerate(scores):
            sampled_hits[i] += hit_draws(ref, score, draws, picks)
        references.append(ref)
        predictions.append(scores)
        indices.append(draws + offset)
        hits_by_fold.append(fold_hits.reshape(condition_shape))
        offset += len(ref)
    ref = np.concatenate(references)
    scores = np.concatenate(predictions, axis=1)
    draws = np.concatenate(indices, axis=1)
    delta = np.abs(ref - scores)
    point = np.stack([point_hits, delta.mean(axis=1), [spearmanr(ref, row).statistic for row in scores]], axis=1)
    samples = np.stack([sampled_hits, np.stack([row[draws].mean(axis=1) for row in delta]),
                        spearman_draws(ref, scores, draws)], axis=1)
    return Estimates(point.reshape(*condition_shape, 3), samples.reshape(*condition_shape, 3, reps)), hits_by_fold


def matched_three(folds, design):
    picks = design["holdout_picks_per_fold"]
    counts = np.zeros((6, 2), dtype=int)
    references, pooled_predictions = [], []
    for fold in folds:
        raw = fold["matched_three"].mean(axis=1)
        order = np.argsort(fold["ids"])
        ref = fold["reference"]
        for slot, panel in enumerate(raw):
            counts[slot] += [count_hits(ref[order], row[order], picks) for row in panel]
        references.append(ref)
        pooled_predictions.append(raw)
    ref = np.concatenate(references)
    scores = np.concatenate(pooled_predictions, axis=-1)[1:].reshape(10, len(ref))
    rng = np.random.default_rng(design["bootstrap_seed"])
    indices = rng.integers(len(ref), size=(design["bootstrap_replicates"], len(ref)))
    points = np.array([spearmanr(ref, row).statistic for row in scores]).reshape(5, 2).mean(axis=0)
    sampled = spearman_draws(ref, scores, indices).reshape(5, 2, -1).mean(axis=0)
    return {
        "bcn_minus_dan_random_spearman": {"delta_spearman": float(points[0] - points[1]),
                                         "ci95": np.quantile(sampled[0] - sampled[1], [0.025, 0.975]).tolist()},
        "chosen_hits": dict(zip(design["models"], counts[0].tolist(), strict=True)),
        "random_hits_by_slot": [dict(zip(design["models"], row.tolist(), strict=True)) for row in counts[1:]],
        "random_mean_hits": dict(zip(design["models"], counts[1:].mean(axis=0).tolist(), strict=True)),
    }


def budget(folds, design):
    estimated, _ = affinity(folds, "budget", design)
    index = {b: i for i, b in enumerate(design["budgets"])}
    models = design["models"]
    names = [*design["budget_schedules"], "mean_of_schedules"]
    summaries = {}
    for name, fit in zip(names, (estimated[0], estimated[1], estimated.mean(axis=0)), strict=True):
        rows = {str(b): {model: fit[i, j].metrics() for j, model in enumerate(models)} for b, i in index.items()}
        for b, i in index.items():
            rows[str(b)]["bcn_minus_dan"] = (fit[i, 0] - fit[i, 1]).metrics()
        changes = {f"{b}_minus_{a}": {model: (fit[index[b], j] - fit[index[a], j]).metrics()
                                      for j, model in enumerate(models)} for b, a in design["budget_comparisons"]}
        summaries[name] = {"budgets": rows, "within_model": changes}
    return summaries


def replay(folds, design):
    ranks, hits_by_fold = affinity(folds, "replay", design)
    rng = np.random.default_rng(design["bootstrap_seed"])
    reps = design["bootstrap_replicates"]
    draws = []
    count = 0
    for fold in folds:
        n = fold["replay_loss"].shape[-1]
        draws.append(rng.integers(n, size=(reps, n)) + count)
        count += n
    draws = np.concatenate(draws, axis=1)
    loss = np.concatenate([fold["replay_loss"] for fold in folds], axis=-1)
    samples = np.stack([row[draws].mean(axis=1) for row in loss.reshape(-1, count)])
    brightness = Estimates(loss.mean(axis=-1)[..., None], samples.reshape(*loss.shape[:-1], 1, reps))

    def summarize(a, b):
        return {**a.metrics(), **b.metrics(("hidden_brightness_ce",))}

    stages = {}
    for i, b in enumerate(design["replay_budgets"]):
        a = [ranks[0, i], ranks[1, i], ranks[2:, i].mean(axis=0)]
        c = [brightness[0, i], brightness[1, i], brightness[2:, i].mean(axis=0)]
        stages[str(b)] = {
            **{name: summarize(x, y) for name, x, y in zip(("adaptive", "spacing", "random_mean"), a, c, strict=True)},
            "adaptive_minus_spacing": summarize(a[0] - a[1], c[0] - c[1]),
            "adaptive_minus_random": summarize(a[0] - a[2], c[0] - c[2]),
            "random_paths": {arm: summarize(ranks[j, i], brightness[j, i])
                             for j, arm in enumerate(design["replay_arms"]) if j >= 2},
        }

    primary = design["replay_primary_budget"]
    stage = design["replay_budgets"].index(primary)
    gaps = [{"fold": fold, "adaptive_minus_spacing": int(h[0, stage] - h[1, stage]),
             "adaptive_minus_random": float(h[0, stage] - h[2:, stage].mean())}
            for fold, h in enumerate(hits_by_fold)]
    comparisons = {key: {"hits_gain": stages[str(primary)][key]["hits"]["estimate"],
                         "folds_positive": sum(row[key] > 0 for row in gaps)}
                   for key in ("adaptive_minus_spacing", "adaptive_minus_random")}
    met = all(row["hits_gain"] >= design["replay_minimum_gain"]
              and row["folds_positive"] >= design["replay_minimum_positive_folds"] for row in comparisons.values())
    return stages, {"comparisons": comparisons, "fold_gaps": gaps, "met_practical_criterion": met}


def verify_values(actual, expected, path="results"):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"{path} keys differ")
        for key in expected:
            verify_values(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"{path} length differs")
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            verify_values(a, e, f"{path}[{i}]")
    elif isinstance(expected, bool):
        if actual is not expected:
            raise ValueError(f"{path}: expected {expected}, got {actual}")
    elif not np.isclose(actual, expected, atol=1e-9, rtol=0):
        raise ValueError(f"{path}: expected {expected}, got {actual}")


def main():
    for line in (DATA / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if Path(name).name != name or sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
    design = json.loads((DATA / "design.json").read_text(encoding="utf-8"))
    expected = json.loads((DATA / "expected.json").read_text(encoding="utf-8"))
    folds = []
    for number, count in enumerate(design["fold_sizes"]):
        with np.load(DATA / f"fold_{number}.npz", allow_pickle=False) as values:
            fold = {key: values[key] for key in values.files}
        if len(fold["ids"]) != count or fold["reference"].shape != (count,):
            raise ValueError(f"Wrong affinity scoring population in fold {number}")
        folds.append(fold)
    if len(np.unique(np.concatenate([fold["ids"] for fold in folds]))) != sum(design["fold_sizes"]):
        raise ValueError("A held-out identifier appears more than once.")

    stages, primary = replay(folds, design)
    actual = {"matched_three": matched_three(folds, design), "budget": budget(folds, design),
              "replay": stages, "replay_primary": primary}
    verify_values(actual, expected)
    print("Verified shared three-dose evaluation, matched budget sweep, and sequential replay.")
    print("All published point estimates and paired intervals in the scoring bundle match.")
    print("Five-concentration mean shortlists:", {
        model: actual["budget"]["mean_of_schedules"]["budgets"]["5"][model]["hits"]["estimate"]
        for model in design["models"]
    })


if __name__ == "__main__":
    main()
