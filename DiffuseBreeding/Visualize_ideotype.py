"""Summarize and plot the output of generate_ideotype."""

import numpy as np
import pandas as pd


def _spearman(a, b):
    return float(np.corrcoef(pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy())[0, 1])


def plot_ideotype_results(result, population_phenotypes=None, true_generated=None,
                          top_n=10, show=True, save_path=None, figsize=None):
    """List the best predicted phenotype from `generate_ideotype` and plot the results.

    result                : IdeotypeResult returned by generate_ideotype
    population_phenotypes : observed phenotypes of the real population (e.g. total_scores).
                            Optional, used for comparison in the histogram and printout.
    true_generated        : optional true (exact-rule) score of every generated candidate, in the
                            same order as result.predicted. Only available for simulated data.
                            When given, a predicted-vs-true scatter is added as a left panel.
    top_n                 : number of top candidates to highlight / list
    show, save_path       : display the figure and/or save it to a file

    Returns (summary DataFrame, matplotlib Figure).
    """
    import matplotlib.pyplot as plt

    predicted = np.asarray(result.predicted, dtype=float)
    best_idx = int(result.best_index)
    top_idx = np.argsort(predicted)[::-1][:min(top_n, len(predicted))]
    pop = None if population_phenotypes is None else np.asarray(population_phenotypes, dtype=float)
    truth = None if true_generated is None else np.asarray(true_generated, dtype=float)
    if truth is not None and len(truth) != len(predicted):
        raise ValueError(f"true_generated has {len(truth)} values but result has {len(predicted)} candidates")

    # ---- summary table --------------------------------------------------------------------
    rows = [("Best predicted phenotype (ideotype)", float(predicted[best_idx])),
            ("Best candidate index", best_idx),
            ("Generated pool mean (predicted)", float(predicted.mean())),
            ("Generated pool SD (predicted)", float(predicted.std()))]
    if pop is not None:
        rows += [("Population mean (observed)", float(pop.mean())),
                 ("Population best (observed)", float(pop.max())),
                 ("Best predicted - population best", float(predicted[best_idx] - pop.max()))]
    if truth is not None:
        rows += [("True score of top pick", float(truth[best_idx])),
                 ("Predictor overestimate of top pick", float(predicted[best_idx] - truth[best_idx])),
                 ("Best TRUE value in pool", float(truth.max())),
                 ("Pearson r (predicted vs true)", float(np.corrcoef(predicted, truth)[0, 1])),
                 ("Spearman (predicted vs true)", _spearman(predicted, truth))]
    summary = pd.DataFrame(rows, columns=["metric", "value"])

    print("=== IDEOTYPE RESULTS ===")
    print(f"Best predicted phenotype: {predicted[best_idx]:.3f} (candidate {best_idx})")
    print(summary.iloc[2:].to_string(index=False, header=False,
                                     float_format=lambda v: f"{v:.3f}"))
    print(f"\nTop {len(top_idx)} candidates (ranked by predictor):")
    print(pd.DataFrame({"candidate_index": top_idx, "predicted_phenotype": predicted[top_idx]
                        }).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---- figure ---------------------------------------------------------------------------
    ncols = 2 if truth is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=figsize or (12 if ncols == 2 else 6.5, 4.2))
    axes = np.atleast_1d(axes)

    if truth is not None:
        ax = axes[0]
        ax.scatter(truth, predicted, s=8, alpha=0.5, label="generated pool")
        ax.scatter(truth[top_idx], predicted[top_idx], s=30, color="C3",
                   label=f"top {len(top_idx)} by predictor")
        lim = [min(truth.min(), predicted.min()), max(truth.max(), predicted.max())]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_xlabel("true score (exact rules)")
        ax.set_ylabel("predicted score")
        ax.set_title("Predictor vs truth on generated individuals")
        ax.legend()

    ax = axes[-1]
    if truth is not None:
        gen_vals, gen_label, best_val = truth, "diffusion pool (true)", truth[best_idx]
        xlabel, best_label = "true score", "top pick (true)"
    else:
        gen_vals, gen_label, best_val = predicted, "diffusion pool (predicted)", predicted[best_idx]
        xlabel, best_label = "phenotype", "best predicted (ideotype)"
    if pop is not None:
        ax.hist(pop, bins=40, alpha=0.6, density=True, label="real population")
    ax.hist(gen_vals, bins=40, alpha=0.6, density=True, label=gen_label)
    ax.axvline(best_val, color="C3", ls="--", label=best_label)
    ax.set_xlabel(xlabel)
    ax.set_title("Score distributions" if truth is None else "True score distributions")
    ax.legend()

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    return summary, fig
