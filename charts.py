"""CreditGuard AI - grafik fonksiyonları (matplotlib).

Renkler doğrulanmış bir palete dayanır: sınıflar/modeller sabit sırayla
mavi, turuncu, aqua; risk sınıfları durum renkleri (yeşil/sarı/kırmızı) ve
her zaman metin etiketiyle birlikte gösterilir (renk tek başına anlam taşımaz).
"""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from model import (  # noqa: E402
    CREDIT_HISTORY_VALUES,
    ENGINEERED,
    FEATURE_LABELS,
    LATE_PAYMENT_VALUES,
    NUMERIC_RAW,
    RISK_COLORS,
    RISK_LABELS,
    RISK_THRESHOLDS,
    TARGET,
    add_features,
    risk_keys,
)

INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
RED = "#ec4647"

CLASS_COLORS = {0: BLUE, 1: ORANGE}
CLASS_NAMES = {0: "Geri ödedi", 1: "Temerrüt"}
MODEL_COLORS = [BLUE, ORANGE, AQUA]
MODEL_STYLES = ["-", "--", ":"]

SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#338ced", "#0e3d7e"])
DIV_CMAP = LinearSegmentedColormap.from_list("div_br", [BLUE, "#efefef", RED])

EXTRA_LABELS = {
    "borc_gelir_orani": "Borç / yıllık gelir",
    "kredi_gelir_orani": "Kredi / yıllık gelir",
    "taksit_gelir_orani": "Taksit / aylık gelir",
    TARGET: "Temerrüt",
}


def _label(col: str) -> str:
    return FEATURE_LABELS.get(col) or EXTRA_LABELS.get(col, col)


def _clean(ax, grid_axis: str = "y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9, length=3)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_facecolor("white")


def _fig(w=7.0, h=4.2):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor("white")
    _clean(ax)
    return fig, ax


def _title(ax, text, sub: str | None = None):
    ax.set_title(text, loc="left", fontsize=11, fontweight="bold", color=INK, pad=26 if sub else 8)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")


def fig_to_png(fig, dpi: int = 160) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    return buf.getvalue()


def save(fig, path, dpi: int = 160):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _fmt_value(col: str, v) -> str:
    if isinstance(v, str):
        return v
    if col == "calisma_suresi_yil":
        return f"{v:.1f} yıl"
    if col == "yas":
        return f"{v:.0f}"
    if col == "kredi_vadesi_ay":
        return f"{v:.0f} ay"
    return f"{v:,.0f} TL".replace(",", ".")


# --------------------------------------------------------------------------- #
# Veri analizi grafikleri
# --------------------------------------------------------------------------- #
def plot_target_distribution(df: pd.DataFrame):
    fig, ax = _fig(5.2, 3.8)
    counts = df[TARGET].value_counts().sort_index()
    total = counts.sum()
    xs = [CLASS_NAMES[i] for i in counts.index]
    bars = ax.bar(xs, counts.values, color=[CLASS_COLORS[i] for i in counts.index], width=0.5)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n%{v / total * 100:.1f}".replace(",", "."),
                ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_ylabel("Başvuru sayısı", color=INK2, fontsize=9)
    _title(ax, "Hedef değişken dağılımı", "Sınıflar dengesiz: model eğitiminde ağırlıklandırma kullanılır")
    return fig


def plot_numeric_distributions(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4))
    fig.patch.set_facecolor("white")
    for ax, col in zip(axes.ravel(), NUMERIC_RAW):
        _clean(ax)
        lo, hi = df[col].quantile([0.005, 0.995])
        bins = np.linspace(lo, hi, 30)
        for cls in (0, 1):
            data = df.loc[df[TARGET] == cls, col].dropna()
            ax.hist(data, bins=bins, density=True, histtype="stepfilled", alpha=0.28, color=CLASS_COLORS[cls])
            ax.hist(data, bins=bins, density=True, histtype="step", linewidth=1.6, color=CLASS_COLORS[cls],
                    label=CLASS_NAMES[cls])
        ax.set_title(_label(col), loc="left", fontsize=10, color=INK)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=9, labelcolor=INK2)
    fig.suptitle("Sayısal değişkenlerin sınıfa göre dağılımı", x=0.01, ha="left", fontsize=12,
                 fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_correlation(df: pd.DataFrame):
    cols = NUMERIC_RAW + ENGINEERED + [TARGET]
    corr = add_features(df)[cols].corr()
    labels = [_label(c) for c in cols]
    fig, ax = plt.subplots(figsize=(8.6, 7))
    fig.patch.set_facecolor("white")
    im = ax.imshow(corr.values, cmap=DIV_CMAP, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), labels, rotation=45, ha="right", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(cols)), labels, fontsize=8.5, color=INK2)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.6 else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(colors=INK2, labelsize=8)
    cb.outline.set_visible(False)
    ax.set_title("Korelasyon matrisi", loc="left", fontsize=11, fontweight="bold", color=INK, pad=10)
    fig.tight_layout()
    return fig


def plot_default_rate_by_category(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
    fig.patch.set_facecolor("white")
    for ax, col, order in (
        (axes[0], "kredi_gecmisi", CREDIT_HISTORY_VALUES),
        (axes[1], "gecikmis_odeme", LATE_PAYMENT_VALUES),
    ):
        _clean(ax)
        g = df.dropna(subset=[col]).groupby(col)[TARGET].agg(["mean", "size"]).reindex(order)
        bars = ax.bar(order, g["mean"] * 100, color=BLUE, width=0.5)
        for b, (rate, n) in zip(bars, zip(g["mean"] * 100, g["size"])):
            ax.text(b.get_x() + b.get_width() / 2, rate, f"%{rate:.1f}\n(n={n:,})".replace(",", "."),
                    ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_title(_label(col), loc="left", fontsize=10, color=INK)
    axes[0].set_ylabel("Temerrüt oranı (%)", color=INK2, fontsize=9)
    axes[0].set_ylim(0, max(axes[0].get_ylim()[1], 1) * 1.2)
    fig.suptitle("Kategorilere göre temerrüt oranı", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


# --------------------------------------------------------------------------- #
# Model değerlendirme grafikleri
# --------------------------------------------------------------------------- #
def plot_roc_curves(curves: list[dict]):
    fig, ax = _fig(6.2, 5.2)
    ax.grid(axis="both", color=GRID, linewidth=0.8)
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle="-", label="Rastgele tahmin (AUC 0.50)")
    for i, c in enumerate(curves):
        ax.plot(c["fpr"], c["tpr"], color=MODEL_COLORS[i % 3], linestyle=MODEL_STYLES[i % 3],
                linewidth=2, label=f"{c['name']} (AUC {c['auc']:.3f})")
    ax.set_xlabel("Yanlış pozitif oranı", color=INK2, fontsize=9)
    ax.set_ylabel("Doğru pozitif oranı (Recall)", color=INK2, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK)
    _title(ax, "ROC eğrileri (test seti)")
    return fig


def plot_model_comparison(metrics: dict[str, dict]):
    names = list(metrics)
    order = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
             ("f1", "F1"), ("roc_auc", "ROC-AUC")]
    fig, ax = _fig(8.2, 4.4)
    width = 0.8 / len(names)
    x = np.arange(len(order))
    for i, n in enumerate(names):
        vals = [metrics[n][k] for k, _ in order]
        bars = ax.bar(x + (i - (len(names) - 1) / 2) * width, vals, width * 0.92,
                      color=MODEL_COLORS[i % 3], label=n)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=7.5, color=INK2)
    ax.set_xticks(x, [lbl for _, lbl in order])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Skor", color=INK2, fontsize=9)
    ax.legend(loc="upper center", ncol=len(names), frameon=False, fontsize=9, labelcolor=INK,
              bbox_to_anchor=(0.5, 1.0))
    _title(ax, "Model karşılaştırması (test seti)")
    ax.title.set_position((0, 1.06))
    return fig


def plot_confusion_matrix(cm, title: str = "Karışıklık matrisi"):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    fig.patch.set_facecolor("white")
    ax.imshow(cm, cmap=SEQ_CMAP)
    names = [CLASS_NAMES[0], CLASS_NAMES[1]]
    ax.set_xticks([0, 1], names, fontsize=9, color=INK2)
    ax.set_yticks([0, 1], names, fontsize=9, color=INK2)
    ax.set_xlabel("Tahmin", color=INK2, fontsize=9)
    ax.set_ylabel("Gerçek", color=INK2, fontsize=9)
    thresh = cm.max() * 0.55
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}".replace(",", "."), ha="center", va="center", fontsize=14,
                    fontweight="bold", color="white" if cm[i, j] > thresh else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=10)
    return fig


def plot_feature_importance(labels, means, stds=None):
    order = np.argsort(means)
    labels = [labels[i] for i in order]
    means = np.asarray(means)[order]
    fig, ax = _fig(6.8, 4.2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    err = None if stds is None else np.asarray(stds)[order]
    bars = ax.barh(labels, means, color=BLUE, height=0.55, xerr=err,
                   error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    pad = means.max() * 0.02
    for i, (b, v) in enumerate(zip(bars, means)):
        reach = v + (0 if err is None else err[i])
        ax.text(reach + pad, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, means.max() * 1.3)
    ax.set_xlabel("ROC-AUC kaybı (permütasyon önemi)", color=INK2, fontsize=9)
    _title(ax, "Değişken önem düzeyleri", "Değişken karıştırıldığında modelin ROC-AUC değeri ne kadar düşüyor")
    return fig


def plot_score_distribution(scores, y, thresholds: dict | None = None):
    t = thresholds or RISK_THRESHOLDS
    scores, y = np.asarray(scores), np.asarray(y)
    fig, ax = _fig(7.2, 4.0)
    bins = np.linspace(0, 1, 31)
    for cls in (0, 1):
        s = scores[y == cls]
        ax.hist(s, bins=bins, histtype="stepfilled", alpha=0.28, color=CLASS_COLORS[cls])
        ax.hist(s, bins=bins, histtype="step", linewidth=1.6, color=CLASS_COLORS[cls],
                label=f"{CLASS_NAMES[cls]} (n={len(s):,})".replace(",", "."))
    for key in ("low", "high"):
        ax.axvline(t[key], color=INK2, linestyle="--", linewidth=1)
    top = ax.get_ylim()[1]
    ax.text(t["low"] / 2, top * 0.98, RISK_LABELS["low"], ha="center", va="top", fontsize=8.5, color=INK2)
    ax.text((t["low"] + t["high"]) / 2, top * 0.98, RISK_LABELS["mid"], ha="center", va="top", fontsize=8.5, color=INK2)
    ax.text((t["high"] + 1) / 2, top * 0.98, RISK_LABELS["high"], ha="center", va="top", fontsize=8.5, color=INK2)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Risk skoru", color=INK2, fontsize=9)
    ax.set_ylabel("Başvuru sayısı", color=INK2, fontsize=9)
    ax.legend(loc="center right", frameon=False, fontsize=9, labelcolor=INK)
    _title(ax, "Risk skoru dağılımı (test seti)", "Kesikli çizgiler düşük / orta / yüksek risk sınırlarıdır")
    return fig


def plot_risk_bands(scores, y, thresholds: dict | None = None):
    keys = risk_keys(scores, thresholds)
    y = np.asarray(y)
    order = ["low", "mid", "high"]
    n = np.array([(keys == k).sum() for k in order])
    rate = np.array([y[keys == k].mean() * 100 if (keys == k).any() else 0 for k in order])
    fig, ax = _fig(6.6, 4.2)
    bars = ax.bar([RISK_LABELS[k] for k in order], n, color=[RISK_COLORS[k] for k in order], width=0.55)
    total = n.sum()
    for b, cnt, r in zip(bars, n, rate):
        ax.text(b.get_x() + b.get_width() / 2, cnt,
                f"{cnt:,} başvuru (%{cnt / total * 100:.0f})\nGerçek temerrüt: %{r:.1f}".replace(",", "."),
                ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_ylim(0, n.max() * 1.25)
    ax.set_ylabel("Başvuru sayısı", color=INK2, fontsize=9)
    _title(ax, "Risk sınıfı dağılımı (test seti)", "Her sınıfta gerçekleşen temerrüt oranı yukarı doğru artmalıdır")
    return fig


# --------------------------------------------------------------------------- #
# Uygulama / rapor grafikleri
# --------------------------------------------------------------------------- #
def plot_gauge(score: float, thresholds: dict | None = None):
    t = thresholds or RISK_THRESHOLDS
    edges = [0, t["low"], t["high"], 1]
    fig, ax = plt.subplots(figsize=(7, 1.7))
    fig.patch.set_facecolor("white")
    for i, k in enumerate(("low", "mid", "high")):
        ax.barh(0, edges[i + 1] - edges[i], left=edges[i], height=0.5, color=RISK_COLORS[k],
                edgecolor="white", linewidth=2)
        ax.text((edges[i] + edges[i + 1]) / 2, 0, RISK_LABELS[k], ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=INK)
    ax.plot([score], [0.33], marker="v", markersize=11, color=INK, clip_on=False)
    tx = min(max(score, 0.1), 0.9)
    ax.text(tx, 0.52, f"Risk skoru: {score * 100:.1f} / 100", ha="center", va="bottom", fontsize=10,
            fontweight="bold", color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.4, 0.95)
    ax.set_xticks(edges, [f"{e * 100:.0f}" for e in edges])
    ax.tick_params(axis="x", colors=INK2, labelsize=8.5, length=3)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    fig.tight_layout()
    return fig


def plot_effects(effects: list[dict]):
    rows = list(reversed(effects))  # en etkili üstte
    labels = [f"{r['label']}: {_fmt_value(r['feature'], r['value'])}" for r in rows]
    vals = np.array([r["effect"] * 100 for r in rows])
    fig, ax = _fig(7.2, 0.45 * len(rows) + 1.6)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    colors = [RED if v > 0 else BLUE for v in vals]
    bars = ax.barh(labels, vals, color=colors, height=0.55)
    span = max(np.abs(vals).max(), 1)
    for b, v in zip(bars, vals):
        ax.text(v + (span * 0.03 if v >= 0 else -span * 0.03), b.get_y() + b.get_height() / 2,
                f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_xlim(-span * 1.3, span * 1.3)
    ax.set_xlabel("Referans profile göre skor etkisi (puan)   ◀ riski azaltır | riski artırır ▶",
                  color=INK2, fontsize=8.5)
    _title(ax, "Değişkenlerin bu başvuruya etkisi")
    return fig
