"""CreditGuard AI - Streamlit web arayüzü.

Çalıştırma:
    streamlit run app.py

Önce `python train.py` ile modelin eğitilmiş olması gerekir.
"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import charts
from model import (
    ASSETS_DIR,
    CREDIT_HISTORY_VALUES,
    LATE_PAYMENT_VALUES,
    RISK_LABELS,
    explain_prediction,
    financial_ratios,
    load_artifact,
    load_data,
    out_of_range_warnings,
    predict_one,
    validate_inputs,
)
from report import build_pdf, tl

st.set_page_config(page_title="CreditGuard AI", page_icon="🛡️", layout="wide")


@st.cache_resource
def get_artifact():
    return load_artifact()


@st.cache_data
def get_data():
    return load_data()


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def show_asset(name: str, caption: str | None = None):
    path = ASSETS_DIR / name
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.info(f"{name} bulunamadı. `python train.py` komutunu çalıştırın.")


# --------------------------------------------------------------------------- #
try:
    artifact = get_artifact()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

best = artifact["model_name"]
best_metrics = artifact["metrics"][best]

st.title("🛡️ CreditGuard AI")
st.caption("Yapay Zekâ Destekli Kredi Risk Analiz Sistemi")

with st.sidebar:
    st.subheader("Model")
    st.write(f"**{best}**")
    st.metric("Test ROC-AUC", f"{best_metrics['roc_auc']:.3f}")
    st.metric("Test Recall", f"{best_metrics['recall']:.2f}")
    st.caption(f"Eğitim tarihi: {artifact['trained_at']}")
    st.divider()
    st.caption(
        "Bu uygulama eğitim ve portföy amaçlı bir risk tahmin aracıdır ve sentetik veriyle eğitilmiştir. "
        "Gerçek kredi başvurularında tek başına karar verici olarak kullanılmamalıdır."
    )

tab_analiz, tab_model, tab_veri = st.tabs(["Risk Analizi", "Model Performansı", "Veri Analizi"])

# --------------------------------------------------------------------------- #
# Sekme 1: Risk analizi
# --------------------------------------------------------------------------- #
with tab_analiz:
    st.subheader("Başvuru bilgileri")
    with st.form("basvuru_formu"):
        c1, c2, c3 = st.columns(3)
        with c1:
            yas = st.number_input("Yaş", min_value=18, max_value=80, value=28, step=1)
            calisma = st.number_input("Çalışma süresi (yıl)", min_value=0.0, max_value=60.0, value=4.0, step=0.5)
            gecmis = st.selectbox("Kredi geçmişi", CREDIT_HISTORY_VALUES, index=CREDIT_HISTORY_VALUES.index("İyi"))
        with c2:
            gelir = st.number_input("Aylık gelir (TL)", min_value=0.0, value=45000.0, step=1000.0, format="%.0f")
            borc = st.number_input("Mevcut borç (TL)", min_value=0.0, value=35000.0, step=1000.0, format="%.0f")
            gecikme = st.selectbox("Gecikmiş ödeme", LATE_PAYMENT_VALUES, index=LATE_PAYMENT_VALUES.index("Var"))
        with c3:
            kredi = st.number_input("Kredi miktarı (TL)", min_value=0.0, value=120000.0, step=5000.0, format="%.0f")
            vade = st.number_input("Kredi vadesi (ay)", min_value=1, max_value=120, value=36, step=1)
        submitted = st.form_submit_button("Analiz Et")

    if submitted:
        inputs = {
            "yas": int(yas),
            "aylik_gelir": float(gelir),
            "kredi_miktari": float(kredi),
            "kredi_vadesi_ay": int(vade),
            "mevcut_borc": float(borc),
            "calisma_suresi_yil": float(calisma),
            "kredi_gecmisi": gecmis,
            "gecikmis_odeme": gecikme,
        }
        errors = validate_inputs(inputs)
        if errors:
            st.session_state.pop("analysis", None)
            for e in errors:
                st.error(e)
        else:
            result = predict_one(artifact, inputs)
            effects = explain_prediction(artifact, inputs)
            st.session_state["analysis"] = {
                "inputs": inputs,
                "result": result,
                "effects": effects,
                "pdf": build_pdf(inputs, result, effects, artifact),
            }

    analysis = st.session_state.get("analysis")
    if analysis:
        inputs, result, effects = analysis["inputs"], analysis["result"], analysis["effects"]
        st.divider()
        st.subheader("Analiz sonucu")

        message = f"**{result['risk_label']}** — risk skoru {result['score'] * 100:.1f} / 100"
        if result["risk_key"] == "low":
            st.success(message)
        elif result["risk_key"] == "mid":
            st.warning(message)
        else:
            st.error(message)

        for w in out_of_range_warnings(artifact, inputs):
            st.warning(w)

        show_fig(charts.plot_gauge(result["score"], result["thresholds"]))

        ratios = financial_ratios(inputs)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Aylık taksit (faizsiz)", tl(ratios["Aylık taksit (faizsiz tahmini)"]))
        m2.metric("Taksit / aylık gelir", f"%{ratios['Taksit / aylık gelir'] * 100:.1f}")
        m3.metric("Borç / yıllık gelir", f"%{ratios['Mevcut borç / yıllık gelir'] * 100:.1f}")
        m4.metric("Kredi / yıllık gelir", f"%{ratios['Kredi / yıllık gelir'] * 100:.1f}")

        show_fig(charts.plot_effects(effects))
        st.caption(
            "Her değişken tek tek tipik (referans) bir değere çekildiğinde skorun ne kadar değişeceğini gösterir. "
            "Kırmızı çubuk bu değerin riski artırdığını, mavi çubuk azalttığını belirtir. "
            "Basit bir 'ya şöyle olsaydı' analizidir; kesin bir nedensellik açıklaması değildir."
        )

        st.download_button(
            "📄 PDF raporunu indir",
            data=analysis["pdf"],
            file_name="CreditGuard_AI_Risk_Raporu.pdf",
            mime="application/pdf",
        )

# --------------------------------------------------------------------------- #
# Sekme 2: Model performansı
# --------------------------------------------------------------------------- #
with tab_model:
    st.subheader("Model karşılaştırması")
    rows = []
    for name, m in artifact["metrics"].items():
        rows.append(
            {
                "Model": name + (" ✓ seçilen" if name == best else ""),
                "CV ROC-AUC": round(m["cv_roc_auc_mean"], 3),
                "Accuracy": round(m["accuracy"], 3),
                "Precision": round(m["precision"], 3),
                "Recall": round(m["recall"], 3),
                "F1": round(m["f1"], 3),
                "ROC-AUC": round(m["roc_auc"], 3),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "Model, eğitim verisi üzerindeki 5 katlı çapraz doğrulama ROC-AUC değerine göre seçilmiştir; "
        "diğer metrikler ayrılmış test setindedir."
    )
    if not artifact.get("has_xgboost", False):
        st.info("Bu model eğitilirken XGBoost kurulu değildi; üçüncü model olarak Gradient Boosting kullanıldı.")

    c1, c2 = st.columns(2)
    with c1:
        show_asset("07_model_karsilastirma.png")
        show_asset("09_karisiklik_matrisi.png")
        show_asset("10_skor_dagilimi.png")
    with c2:
        show_asset("08_roc_egrileri.png")
        show_asset("12_degisken_onemi.png")
        show_asset("11_risk_sinifi_dagilimi.png")

    st.subheader("Risk sınıflarının tutarlılığı (test seti)")
    band_rows = [
        {
            "Risk sınıfı": b["label"],
            "Başvuru": b["n"],
            "Pay": f"%{b['share'] * 100:.1f}",
            "Gerçek temerrüt oranı": "-" if b["default_rate"] is None else f"%{b['default_rate'] * 100:.1f}",
        }
        for b in artifact["bands"].values()
    ]
    st.dataframe(pd.DataFrame(band_rows), hide_index=True)

# --------------------------------------------------------------------------- #
# Sekme 3: Veri analizi
# --------------------------------------------------------------------------- #
with tab_veri:
    df = get_data()
    st.subheader("Veri seti")
    k1, k2, k3 = st.columns(3)
    k1.metric("Başvuru sayısı", f"{len(df):,}".replace(",", "."))
    k2.metric("Temerrüt oranı", f"%{df['temerrut'].mean() * 100:.1f}")
    k3.metric("Eksik değer içeren satır", f"{int(df.isna().any(axis=1).sum()):,}".replace(",", "."))
    st.dataframe(df.head(50))
    st.caption("Veri sentetiktir (generate_data.py ile üretilmiştir). Eksik değerler eğitimde pipeline içinde doldurulur.")

    c1, c2 = st.columns(2)
    with c1:
        show_asset("01_hedef_dagilimi.png")
        show_asset("03_korelasyon.png")
    with c2:
        show_asset("04_kategorik_temerrut.png")
    show_asset("02_sayisal_dagilimlar.png")
