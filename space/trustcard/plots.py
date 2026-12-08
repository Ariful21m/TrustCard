"""Figures: calibration curves, decision curves, explanations and validation summaries.

Colours are colour-vision safe (Okabe-Ito); no distinction relies on red versus green.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .metrics import calibration_curve, decision_curve  # noqa: E402

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
MODEL_COLORS = {"core": "#0072B2", "full": "#E69F00"}
SITE_COLORS = {"cleveland": "#000000", "budapest": "#0072B2", "long_beach": "#E69F00", "switzerland": "#CC79A7"}
RAISES, LOWERS = "#D55E00", "#0072B2"
GREY = "#8a8f96"
SIZES = (9, 8, 7)   # base (titles, axis labels), annotations and legends, ticks


def style():
    """Matplotlib settings used by every TrustCard figure."""
    base, mid, small = SIZES
    plt.rcParams.update({
        "font.size": base, "axes.titlesize": base, "axes.labelsize": base, "legend.fontsize": mid,
        "xtick.labelsize": small, "ytick.labelsize": small, "axes.titleweight": "regular", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "xtick.direction": "out",
        "ytick.direction": "out", "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 110,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.8,
    })


def calibration_plot(curves: dict, ax=None, colors: dict | None = None, title: str | None = None, groups: int = 8):
    """curves: {label: (y, p)}. Grouped observed vs predicted risk with Wilson 95% intervals."""
    style()
    if ax is None:
        _, ax = plt.subplots(figsize=(3.5, 3.3))
    ax.plot([0, 1], [0, 1], ls="--", lw=0.9, color=GREY, zorder=0)
    ax.text(0.97, 0.90, "ideal", color=GREY, fontsize=SIZES[2], ha="right", va="bottom", rotation=0)
    for k, (label, (y, p)) in enumerate(curves.items()):
        c = calibration_curve(y, p, groups=groups)
        col = (colors or {}).get(label, OKABE_ITO[k % len(OKABE_ITO)])
        ax.errorbar(c["predicted"], c["observed"], yerr=[c["observed"] - c["lo"], c["hi"] - c["observed"]],
                    fmt="o-", ms=3.5, lw=1.2, elinewidth=0.7, capsize=0, color=col, label=label)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Predicted risk")
    ax.set_ylabel("Observed share with disease")
    ax.set_aspect("equal")
    if len(curves) > 1:
        ax.legend(loc="upper left", handlelength=1.2)
    if title:
        ax.set_title(title)
    return ax


def decision_curve_plot(y, risks: dict, ax=None, colors: dict | None = None, title: str | None = None,
                        tmax: float = 0.8):
    """risks: {label: p}. Net benefit of each model against treating everyone or no one."""
    style()
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 2.8))
    th = np.arange(0.05, tmax + 1e-9, 0.01)
    dc = None
    for k, (label, p) in enumerate(risks.items()):
        dc = decision_curve(y, p, th)
        ax.plot(th, dc["model"], lw=1.6, color=(colors or {}).get(label, OKABE_ITO[k]), label=label)
    ax.plot(th, dc["treat_all"], lw=1.0, ls="--", color=GREY, label="refer everyone")
    ax.axhline(0, lw=0.9, color="black", label="refer no one")
    prev = float(np.mean(y))
    ax.set_ylim(-0.05, max(prev, 0.05) * 1.1)
    ax.set_xlim(th[0] - 0.015, th[-1] + 0.015)
    ax.set_xlabel("Risk threshold for referral")
    ax.set_ylabel("Net benefit")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.6, borderaxespad=0)
    if title:
        ax.set_title(title)
    return ax


def explanation_plot(expl, ax=None, top: int = 9, title: str | None = None):
    """Horizontal bars: how each feature moves this patient's log-odds from an average patient."""
    style()
    e = expl.head(top).iloc[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 0.32 * len(e) + 0.8))
    cols = [RAISES if v > 0 else LOWERS for v in e["contribution"]]
    ax.barh(range(len(e)), e["contribution"], color=cols, height=0.62)
    labels = [f"{l}: {v}" for l, v in zip(e["label"], e["value"])]
    ax.set_yticks(range(len(e)))
    ax.set_yticklabels(labels)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Effect on log-odds of disease (vs average patient)")
    lim = max(0.5, float(np.abs(e["contribution"]).max()) * 1.15)
    ax.set_xlim(-lim, lim)
    ax.text(lim, len(e) - 0.4, "raises risk →", color=RAISES, ha="right", va="bottom", fontsize=SIZES[1])
    ax.text(-lim, len(e) - 0.4, "← lowers risk", color=LOWERS, ha="left", va="bottom", fontsize=SIZES[1])
    ax.set_ylim(-0.6, len(e) + 0.2)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    if title:
        ax.set_title(title)
    return ax


def validation_plot(results: dict, site_labels: dict, models: dict,
                    titles: tuple = ("Discrimination by hospital", "Calibration-in-the-large by hospital")):
    """Two panels: AUROC with 95% CI, and observed/expected ratio, per site and model.

    results: {model: {site: summary-dict}}; models: {model: label}; site_labels: {site: tick label}.
    """
    style()
    sites = list(site_labels)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.42})
    off = np.linspace(-0.12, 0.12, len(models))
    handles = []
    for k, (m, mlabel) in enumerate(models.items()):
        col = MODEL_COLORS.get(m, OKABE_ITO[k])
        xs = np.arange(len(sites)) + off[k]
        auc = [results[m][s]["auroc"] for s in sites]
        lo = [results[m][s]["auroc_lo"] for s in sites]
        hi = [results[m][s]["auroc_hi"] for s in sites]
        h = axes[0].errorbar(xs, auc, yerr=[np.subtract(auc, lo), np.subtract(hi, auc)], fmt="o", ms=4, color=col,
                             elinewidth=0.9, capsize=0, label=mlabel)
        handles.append(h)
        oe = [results[m][s]["o_e"] for s in sites]
        axes[1].plot(xs, oe, "o", ms=4.5, color=col)
    axes[0].axhline(0.5, color=GREY, lw=0.8, ls=":")
    axes[0].text(len(sites) - 0.55, 0.505, "chance", color=GREY, fontsize=SIZES[2], ha="right", va="bottom")
    axes[0].set_ylim(0.45, 1.0)
    axes[0].set_ylabel("AUROC (95% CI)")
    axes[1].axhspan(1 / 1.2, 1.2, color="#e8eef3", zorder=0)
    axes[1].axhline(1, color=GREY, lw=0.9, ls="--")
    axes[1].set_yscale("log")
    axes[1].set_yticks([0.5, 0.75, 1, 1.5, 2])
    axes[1].set_yticklabels(["0.5", "0.75", "1", "1.5", "2"])
    axes[1].minorticks_off()
    axes[1].set_ylim(0.45, 2.3)
    axes[1].set_ylabel("Observed / expected cases")
    axes[1].text(-0.45, 1.21, "within 20% of 1", color=GREY, fontsize=SIZES[2], ha="left", va="bottom")
    for ax, ttl in zip(axes, titles):
        ax.set_xticks(range(len(sites)))
        ax.set_xticklabels([site_labels[s] for s in sites])
        ax.set_xlim(-0.5, len(sites) - 0.5)
        ax.set_title(ttl)
    fig.legend(handles=handles, loc="lower center", ncol=len(models), bbox_to_anchor=(0.5, -0.17), handletextpad=0.3)
    return fig


def calibration_grid(curves: dict, titles: dict, color: str = "#0072B2", groups: int = 6):
    """One calibration panel per site, side by side with a shared y-axis. curves: {site: (y, p)}."""
    style()
    n = len(curves)
    fig, axes = plt.subplots(1, n, figsize=(7.2, 2.35), sharey=True, gridspec_kw={"wspace": 0.12})
    axes = np.atleast_1d(axes)
    for ax, (site, (y, p)) in zip(axes, curves.items()):
        ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color=GREY, zorder=0)
        c = calibration_curve(y, p, groups=groups)
        ax.errorbar(c["predicted"], c["observed"], yerr=[c["observed"] - c["lo"], c["hi"] - c["observed"]],
                    fmt="o-", ms=3, lw=1.1, elinewidth=0.6, capsize=0, color=color)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([0, 0.5, 1])
        ax.set_aspect("equal")
        ax.set_title(titles.get(site, site), fontsize=SIZES[1])
        ax.set_xlabel("Predicted risk", fontsize=SIZES[1])
    axes[0].set_ylabel("Observed share")
    return fig


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    return path
