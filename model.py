"""CreditGuard AI - model katmanı.

Veri temizleme, özellik mühendisliği, model tanımları, risk sınıflandırması,
tek başvuru için tahmin ve açıklama fonksiyonları burada toplanır.
train.py eğitimi, app.py arayüzü bu modülü kullanır.

Not: Eğitim ve portföy amaçlı bir araçtır; gerçek kredi kararında tek başına
karar verici olarak kullanılmamalıdır.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

try:  # XGBoost opsiyoneldir; yoksa sklearn'ün gradient boosting modeli kullanılır
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except Exception:  # pragma: no cover
    HAS_XGBOOST = False

# --------------------------------------------------------------------------- #
# Yollar ve sabitler
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "credit_data.csv"
MODEL_PATH = BASE_DIR / "models" / "credit_model.pkl"
REPORTS_DIR = BASE_DIR / "reports"
ASSETS_DIR = BASE_DIR / "assets"

RANDOM_STATE = 42
TARGET = "temerrut"

NUMERIC_RAW = [
    "yas",
    "aylik_gelir",
    "kredi_miktari",
    "kredi_vadesi_ay",
    "mevcut_borc",
    "calisma_suresi_yil",
]
CATEGORICAL = ["kredi_gecmisi", "gecikmis_odeme"]
RAW_FEATURES = NUMERIC_RAW + CATEGORICAL
ENGINEERED = ["borc_gelir_orani", "kredi_gelir_orani", "taksit_gelir_orani"]

CREDIT_HISTORY_VALUES = ["Kötü", "Orta", "İyi"]
LATE_PAYMENT_VALUES = ["Yok", "Var"]

FEATURE_LABELS = {
    "yas": "Yaş",
    "aylik_gelir": "Aylık gelir",
    "kredi_miktari": "Kredi miktarı",
    "kredi_vadesi_ay": "Kredi vadesi",
    "mevcut_borc": "Mevcut borç",
    "calisma_suresi_yil": "Çalışma süresi",
    "kredi_gecmisi": "Kredi geçmişi",
    "gecikmis_odeme": "Gecikmiş ödeme",
}

# Risk skoru (0-1) -> üç sınıf. Eşikler train.py çıktısındaki bant analizine
# göre seçilmiştir: her bantta gerçek temerrüt oranı belirgin biçimde artar.
RISK_THRESHOLDS = {"low": 0.30, "high": 0.60}
RISK_LABELS = {"low": "Düşük Risk", "mid": "Orta Risk", "high": "Yüksek Risk"}
RISK_COLORS = {"low": "#0aac23", "mid": "#fbb315", "high": "#dc3c3d"}


# --------------------------------------------------------------------------- #
# Veri yükleme ve temizleme
# --------------------------------------------------------------------------- #
def load_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Tekrarları, geçersiz değerleri ve hedefi eksik satırları temizler.

    Eksik değerler burada doldurulmaz; veri sızıntısını önlemek için
    imputation, modelin pipeline'ı içinde (yalnızca eğitim verisiyle) yapılır.
    """
    report: dict = {"baslangic_satir": int(len(df))}
    out = df.copy()

    before = len(out)
    out = out.drop_duplicates()
    report["tekrar_eden_satir"] = int(before - len(out))

    for col in NUMERIC_RAW:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # Mantıksız değerleri eksik say
    invalid = {
        "yas": (out["yas"] < 18) | (out["yas"] > 100),
        "aylik_gelir": out["aylik_gelir"] <= 0,
        "kredi_miktari": out["kredi_miktari"] <= 0,
        "kredi_vadesi_ay": out["kredi_vadesi_ay"] <= 0,
        "mevcut_borc": out["mevcut_borc"] < 0,
        "calisma_suresi_yil": out["calisma_suresi_yil"] < 0,
    }
    report["gecersiz_deger"] = {}
    for col, mask in invalid.items():
        report["gecersiz_deger"][col] = int(mask.sum())
        out.loc[mask, col] = np.nan

    for col, allowed in (
        ("kredi_gecmisi", CREDIT_HISTORY_VALUES),
        ("gecikmis_odeme", LATE_PAYMENT_VALUES),
    ):
        out[col] = out[col].astype("object").where(out[col].isin(allowed), np.nan)

    before = len(out)
    out = out.dropna(subset=[TARGET]).reset_index(drop=True)
    out[TARGET] = out[TARGET].astype(int)
    report["hedefi_eksik_satir"] = int(before - len(out))

    report["eksik_degerler"] = {
        c: int(v) for c, v in out[RAW_FEATURES].isna().sum().items() if v > 0
    }
    report["son_satir"] = int(len(out))
    return out, report


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Finansal oran özellikleri. Pipeline'ın ilk adımıdır."""
    out = df.copy()
    gelir = out["aylik_gelir"].where(out["aylik_gelir"] > 0)
    vade = out["kredi_vadesi_ay"].where(out["kredi_vadesi_ay"] > 0)
    out["borc_gelir_orani"] = out["mevcut_borc"] / (gelir * 12)
    out["kredi_gelir_orani"] = out["kredi_miktari"] / (gelir * 12)
    out["taksit_gelir_orani"] = (out["kredi_miktari"] / vade) / gelir
    return out.replace([np.inf, -np.inf], np.nan)


# --------------------------------------------------------------------------- #
# Model tanımları
# --------------------------------------------------------------------------- #
def build_preprocessor() -> ColumnTransformer:
    numeric = NUMERIC_RAW + ENGINEERED
    num_pipe = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer([("num", num_pipe, numeric), ("cat", cat_pipe, CATEGORICAL)])


def make_pipeline(classifier) -> Pipeline:
    return Pipeline(
        [
            ("features", FunctionTransformer(add_features)),
            ("prep", build_preprocessor()),
            ("clf", classifier),
        ]
    )


def get_models(pos_weight: float = 1.0) -> dict[str, Pipeline]:
    """Karşılaştırılacak modeller. Sınıf dengesizliği için ağırlıklandırma kullanılır."""
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }
    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        )
    else:
        models["Gradient Boosting"] = HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.05,
            max_iter=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
    return {name: make_pipeline(clf) for name, clf in models.items()}


# --------------------------------------------------------------------------- #
# Risk sınıflandırması
# --------------------------------------------------------------------------- #
def risk_key(score: float, thresholds: dict | None = None) -> str:
    t = thresholds or RISK_THRESHOLDS
    if score < t["low"]:
        return "low"
    if score < t["high"]:
        return "mid"
    return "high"


def risk_keys(scores, thresholds: dict | None = None) -> np.ndarray:
    t = thresholds or RISK_THRESHOLDS
    scores = np.asarray(scores)
    return np.where(scores < t["low"], "low", np.where(scores < t["high"], "mid", "high"))


# --------------------------------------------------------------------------- #
# Tahmin ve açıklama
# --------------------------------------------------------------------------- #
def load_artifact(path: Path | str = MODEL_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model dosyası bulunamadı: {path}\nÖnce `python train.py` komutunu çalıştırın."
        )
    return joblib.load(path)


def validate_inputs(inputs: dict) -> list[str]:
    """Kullanıcı girdilerini kontrol eder; hata mesajlarının listesini döndürür."""
    errors = []
    try:
        if not 18 <= inputs["yas"] <= 80:
            errors.append("Yaş 18 ile 80 arasında olmalı.")
        if inputs["aylik_gelir"] <= 0:
            errors.append("Aylık gelir 0'dan büyük olmalı.")
        if inputs["kredi_miktari"] <= 0:
            errors.append("Kredi miktarı 0'dan büyük olmalı.")
        if not 1 <= inputs["kredi_vadesi_ay"] <= 120:
            errors.append("Kredi vadesi 1 ile 120 ay arasında olmalı.")
        if inputs["mevcut_borc"] < 0:
            errors.append("Mevcut borç negatif olamaz.")
        if inputs["calisma_suresi_yil"] < 0:
            errors.append("Çalışma süresi negatif olamaz.")
        elif inputs["calisma_suresi_yil"] > inputs["yas"] - 14:
            errors.append("Çalışma süresi, yaşla tutarlı olmalı (yaş - 14'ten büyük olamaz).")
        if inputs["kredi_gecmisi"] not in CREDIT_HISTORY_VALUES:
            errors.append("Kredi geçmişi: Kötü, Orta veya İyi olmalı.")
        if inputs["gecikmis_odeme"] not in LATE_PAYMENT_VALUES:
            errors.append("Gecikmiş ödeme: Var veya Yok olmalı.")
    except KeyError as exc:
        errors.append(f"Eksik alan: {exc.args[0]}")
    return errors


def out_of_range_warnings(artifact: dict, inputs: dict) -> list[str]:
    """Girdi, modelin eğitildiği aralığın dışındaysa uyarı üretir."""
    warnings = []
    for col, (lo, hi) in artifact.get("training_ranges", {}).items():
        val = inputs.get(col)
        if val is not None and (val < lo or val > hi):
            fmt = lambda x: f"{x:,.0f}".replace(",", ".")  # noqa: E731
            warnings.append(
                f"{FEATURE_LABELS[col]} ({fmt(val)}) modelin eğitim aralığının "
                f"({fmt(lo)} – {fmt(hi)}) dışında; sonuç daha az güvenilir olabilir."
            )
    return warnings


def _score(artifact: dict, frame: pd.DataFrame) -> np.ndarray:
    return artifact["pipeline"].predict_proba(frame[RAW_FEATURES])[:, 1]


def predict_one(artifact: dict, inputs: dict) -> dict:
    """Tek bir başvuru için risk skoru ve sınıfı üretir."""
    frame = pd.DataFrame([inputs])
    score = float(_score(artifact, frame)[0])
    key = risk_key(score, artifact.get("thresholds"))
    return {
        "score": score,
        "risk_key": key,
        "risk_label": RISK_LABELS[key],
        "color": RISK_COLORS[key],
        "thresholds": artifact.get("thresholds", RISK_THRESHOLDS),
    }


def explain_prediction(artifact: dict, inputs: dict) -> list[dict]:
    """Her değişkenin skora etkisini, 'referans profile' göre hesaplar.

    Her değişken tek tek referans değere (eğitim verisi medyanı / en sık sınıf)
    çekilir ve skorun ne kadar değiştiği ölçülür. Pozitif değer, kullanıcının
    girdiği değerin riski referansa göre artırdığını gösterir. Model bağımsız,
    basit bir 'what-if' açıklamasıdır; SHAP gibi kesin bir ayrıştırma değildir.
    """
    reference = artifact["reference"]
    base = float(_score(artifact, pd.DataFrame([inputs]))[0])
    rows = []
    for col in RAW_FEATURES:
        altered = dict(inputs)
        altered[col] = reference[col]
        alt_score = float(_score(artifact, pd.DataFrame([altered]))[0])
        rows.append(
            {
                "feature": col,
                "label": FEATURE_LABELS[col],
                "value": inputs[col],
                "reference": reference[col],
                "effect": base - alt_score,
            }
        )
    rows.sort(key=lambda r: abs(r["effect"]), reverse=True)
    return rows


def financial_ratios(inputs: dict) -> dict:
    """Arayüzde ve raporda gösterilen özet finansal oranlar."""
    yillik = inputs["aylik_gelir"] * 12
    return {
        "Aylık taksit (faizsiz tahmini)": inputs["kredi_miktari"] / inputs["kredi_vadesi_ay"],
        "Taksit / aylık gelir": inputs["kredi_miktari"] / inputs["kredi_vadesi_ay"] / inputs["aylik_gelir"],
        "Mevcut borç / yıllık gelir": inputs["mevcut_borc"] / yillik,
        "Kredi / yıllık gelir": inputs["kredi_miktari"] / yillik,
    }
