"""CreditGuard AI - eğitim betiği.

Kullanım:
    python train.py

Adımlar: veri yükleme -> temizleme -> keşifsel analiz grafikleri -> eğitim/test
ayrımı -> model karşılaştırması (CV + test) -> en iyi modelin seçimi ->
değerlendirme grafikleri -> models/credit_model.pkl, reports/metrics.json ve
reports/model_performans_raporu.md çıktıları.
"""
from __future__ import annotations

import json
from datetime import datetime

import joblib
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

import charts
from model import (
    ASSETS_DIR,
    CATEGORICAL,
    FEATURE_LABELS,
    HAS_XGBOOST,
    MODEL_PATH,
    NUMERIC_RAW,
    RANDOM_STATE,
    RAW_FEATURES,
    REPORTS_DIR,
    RISK_LABELS,
    RISK_THRESHOLDS,
    TARGET,
    clean_data,
    get_models,
    load_data,
    risk_keys,
)


def evaluate(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }


def band_analysis(scores, y) -> dict:
    keys = risk_keys(scores, RISK_THRESHOLDS)
    out = {}
    for k in ("low", "mid", "high"):
        mask = keys == k
        out[k] = {
            "label": RISK_LABELS[k],
            "n": int(mask.sum()),
            "share": float(mask.mean()),
            "default_rate": float(np.asarray(y)[mask].mean()) if mask.any() else None,
        }
    return out


def write_report(path, info: dict) -> None:
    m = info["metrics"]
    best = info["best_model"]
    cr = info["clean_report"]

    rows = "\n".join(
        f"| {n} | {v['cv_roc_auc_mean']:.3f} ± {v['cv_roc_auc_std']:.3f} | {v['accuracy']:.3f} | "
        f"{v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['roc_auc']:.3f} |"
        for n, v in m.items()
    )
    bands = "\n".join(
        f"| {b['label']} | {b['n']} | %{b['share'] * 100:.1f} | %{b['default_rate'] * 100:.1f} |"
        for b in info["bands"].values()
        if b["default_rate"] is not None
    )
    imp = "\n".join(f"| {r['label']} | {r['mean']:.4f} | {r['std']:.4f} |" for r in info["importance"])
    (tn, fp), (fn, tp) = m[best]["confusion_matrix"]
    xgb_note = (
        "XGBoost kütüphanesi kullanıldı."
        if HAS_XGBOOST
        else "Bu eğitim ortamında XGBoost kurulu olmadığından üçüncü model olarak scikit-learn "
        "`HistGradientBoostingClassifier` (gradient boosting) kullanıldı. XGBoost kuruluysa "
        "`train.py` otomatik olarak XGBoost'u kullanır."
    )
    eksik = ", ".join(f"{k}: {v}" for k, v in cr["eksik_degerler"].items()) or "yok"

    text = f"""# CreditGuard AI – Model Performans Raporu

Oluşturulma: {info['trained_at']}

> Eğitim ve portföy amaçlı bir risk tahmin aracıdır. Veri **sentetiktir**; gerçek kredi
> kararlarında tek başına karar verici olarak kullanılmamalıdır.

## 1. Veri

- Toplam başvuru: **{cr['son_satir']}** (eğitim: {info['n_train']}, test: {info['n_test']}; tabakalı ayrım)
- Temerrüt oranı: **%{info['default_rate'] * 100:.1f}** (sınıflar dengesiz)
- Temizlik: {cr['tekrar_eden_satir']} tekrar eden satır, {cr['hedefi_eksik_satir']} hedefi eksik satır kaldırıldı
- Eksik değerler (pipeline içinde doldurulur: sayısal → medyan, kategorik → en sık değer): {eksik}
- Özellik mühendisliği: borç/yıllık gelir, kredi/yıllık gelir, taksit/aylık gelir oranları

## 2. Modeller ve sonuçlar

Tüm modeller aynı ön işleme pipeline'ını kullanır; sınıf dengesizliği için ağırlıklandırma uygulanmıştır.
{xgb_note}

| Model | CV ROC-AUC (5 kat, eğitim) | Accuracy | Precision | Recall | F1 | ROC-AUC (test) |
|---|---|---|---|---|---|---|
{rows}

Karar eşiği 0.5'tir. En iyi model, **eğitim verisi üzerindeki çapraz doğrulama ROC-AUC** değerine
göre seçilmiştir (test seti seçimde kullanılmamıştır): **{best}**.

![Model karşılaştırması](../assets/07_model_karsilastirma.png)
![ROC eğrileri](../assets/08_roc_egrileri.png)

### Karışıklık matrisi – {best}

| | Tahmin: Geri ödedi | Tahmin: Temerrüt |
|---|---|---|
| **Gerçek: Geri ödedi** | {tn} | {fp} |
| **Gerçek: Temerrüt** | {fn} | {tp} |

![Karışıklık matrisi](../assets/09_karisiklik_matrisi.png)

## 3. Risk sınıflandırması

Risk skoru 0–1 arasındadır ve **kalibre edilmiş bir olasılık değil**, modelin sıralama skorudur
(sınıf ağırlıklandırması skoru yukarı çeker). Sınıflar:
Düşük < {RISK_THRESHOLDS['low']:.2f} ≤ Orta < {RISK_THRESHOLDS['high']:.2f} ≤ Yüksek.

Test setinde her sınıfta gerçekleşen temerrüt oranı (sınıflandırmanın tutarlılık kontrolü):

| Risk sınıfı | Başvuru | Pay | Gerçek temerrüt oranı |
|---|---|---|---|
{bands}

![Risk sınıfı dağılımı](../assets/11_risk_sinifi_dagilimi.png)
![Skor dağılımı](../assets/10_skor_dagilimi.png)

## 4. Değişken önemi (permütasyon, test seti)

| Değişken | ROC-AUC kaybı | Std. sapma |
|---|---|---|
{imp}

![Değişken önemi](../assets/12_degisken_onemi.png)

## 5. Sınırlılıklar

- Veri sentetiktir; metrikler gerçek dünya performansını göstermez.
- Skor kalibre edilmemiştir; "yüzde X olasılıkla temerrüt" diye yorumlanmamalıdır.
- Hiperparametre optimizasyonu yapılmamış, sabit makul değerler kullanılmıştır.
- Modelde cinsiyet, etnik köken gibi korunan nitelikler yoktur; yine de gerçek kullanımda
  adalet (fairness) ve mevzuat değerlendirmesi gerekir.
- Girdi, eğitim aralığının dışındaysa sonuç daha az güvenilirdir.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    ASSETS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    # 1) Veri
    df, clean_report = clean_data(load_data())
    print(f"Veri: {clean_report['son_satir']} satır | temerrüt oranı %{df[TARGET].mean() * 100:.1f}")
    print("Temizlik raporu:", clean_report)

    # 2) Keşifsel analiz grafikleri
    charts.save(charts.plot_target_distribution(df), ASSETS_DIR / "01_hedef_dagilimi.png")
    charts.save(charts.plot_numeric_distributions(df), ASSETS_DIR / "02_sayisal_dagilimlar.png")
    charts.save(charts.plot_correlation(df), ASSETS_DIR / "03_korelasyon.png")
    charts.save(charts.plot_default_rate_by_category(df), ASSETS_DIR / "04_kategorik_temerrut.png")

    # 3) Eğitim / test ayrımı
    X, y = df[RAW_FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    # 4) Model karşılaştırması
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pipelines = get_models(pos_weight)
    metrics, curves, probas = {}, [], {}
    for name, pipe in pipelines.items():
        print(f"\n>> {name}")
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        probas[name] = proba
        res = evaluate(y_test, proba)
        res["cv_roc_auc_mean"] = float(cv_auc.mean())
        res["cv_roc_auc_std"] = float(cv_auc.std())
        metrics[name] = res
        fpr, tpr, _ = roc_curve(y_test, proba)
        curves.append({"name": name, "fpr": fpr, "tpr": tpr, "auc": res["roc_auc"]})
        print(
            f"   CV AUC {res['cv_roc_auc_mean']:.3f} | test: acc {res['accuracy']:.3f} "
            f"prec {res['precision']:.3f} rec {res['recall']:.3f} f1 {res['f1']:.3f} auc {res['roc_auc']:.3f}"
        )

    best_name = max(metrics, key=lambda n: metrics[n]["cv_roc_auc_mean"])
    best_pipe = pipelines[best_name]
    best_scores = probas[best_name]
    print(f"\nSeçilen model (CV ROC-AUC'ye göre): {best_name}")

    # 5) Değerlendirme grafikleri
    charts.save(charts.plot_model_comparison(metrics), ASSETS_DIR / "07_model_karsilastirma.png")
    charts.save(charts.plot_roc_curves(curves), ASSETS_DIR / "08_roc_egrileri.png")
    charts.save(
        charts.plot_confusion_matrix(metrics[best_name]["confusion_matrix"], f"Karışıklık matrisi – {best_name}"),
        ASSETS_DIR / "09_karisiklik_matrisi.png",
    )
    charts.save(charts.plot_score_distribution(best_scores, y_test), ASSETS_DIR / "10_skor_dagilimi.png")
    charts.save(charts.plot_risk_bands(best_scores, y_test), ASSETS_DIR / "11_risk_sinifi_dagilimi.png")

    pi = permutation_importance(
        best_pipe, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=RANDOM_STATE, n_jobs=1
    )
    importance = [
        {"feature": c, "label": FEATURE_LABELS[c], "mean": float(m), "std": float(s)}
        for c, m, s in zip(RAW_FEATURES, pi.importances_mean, pi.importances_std)
    ]
    importance.sort(key=lambda r: r["mean"], reverse=True)
    charts.save(
        charts.plot_feature_importance(
            [r["label"] for r in importance], [r["mean"] for r in importance], [r["std"] for r in importance]
        ),
        ASSETS_DIR / "12_degisken_onemi.png",
    )

    bands = band_analysis(best_scores, y_test)
    for b in bands.values():
        rate = "-" if b["default_rate"] is None else f"%{b['default_rate'] * 100:.1f}"
        print(f"   {b['label']:<12} n={b['n']:<5} pay=%{b['share'] * 100:.0f} gerçek temerrüt={rate}")

    # 6) Çıktılar
    reference = {c: float(X_train[c].median()) for c in NUMERIC_RAW}
    reference.update({c: X_train[c].mode()[0] for c in CATEGORICAL})
    training_ranges = {c: (float(X_train[c].min()), float(X_train[c].max())) for c in NUMERIC_RAW}

    info = {
        "model_name": best_name,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "default_rate": float(y.mean()),
        "has_xgboost": HAS_XGBOOST,
        "thresholds": dict(RISK_THRESHOLDS),
        "metrics": metrics,
        "best_model": best_name,
        "bands": bands,
        "importance": importance,
        "clean_report": clean_report,
    }
    artifact = {
        "pipeline": best_pipe,
        "reference": reference,
        "training_ranges": training_ranges,
        "thresholds": dict(RISK_THRESHOLDS),
        **info,
    }
    joblib.dump(artifact, MODEL_PATH)
    (REPORTS_DIR / "metrics.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(REPORTS_DIR / "model_performans_raporu.md", info)
    print(f"\nModel kaydedildi: {MODEL_PATH}")
    print(f"Rapor: {REPORTS_DIR / 'model_performans_raporu.md'}")


if __name__ == "__main__":
    main()
