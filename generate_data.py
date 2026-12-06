"""CreditGuard AI - Sentetik kredi başvuru verisi üretici.

Gerçek müşteri verisi kullanılmaz; veri, finansal mantığa uygun ilişkilerle
(gelir, borç, kredi geçmişi, gecikme vb.) üretilir. Eksik veriler bilerek eklenir
ki veri temizleme adımı gerçekçi olsun.

Kullanım:
    python generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N = 5000
OUT = Path(__file__).parent / "data" / "credit_data.csv"


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate(n: int = N, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    yas = np.clip(rng.normal(37, 10, n).round(), 20, 68).astype(int)

    # Gelir: yaş ve deneyimle artan, sağa çarpık dağılım (TL / ay)
    gelir = np.exp(rng.normal(10.35, 0.5, n)) * (1 + (yas - 20) * 0.008)
    gelir = np.clip(gelir, 17_000, 250_000).round(-2)

    max_calisma = np.maximum(yas - 20, 0)
    calisma = np.minimum(rng.gamma(2.2, 3.0, n), max_calisma).round(1)

    vade = rng.choice([12, 24, 36, 48, 60], size=n, p=[0.15, 0.25, 0.30, 0.15, 0.15])

    # Kredi miktarı: yıllık gelirle ilişkili
    kredi = gelir * rng.uniform(1.0, 9.0, n)
    kredi = np.clip(kredi, 10_000, 1_500_000).round(-3)

    # Mevcut borç: gelirin katları
    borc = gelir * rng.gamma(1.6, 1.2, n) * rng.binomial(1, 0.82, n)
    borc = np.clip(borc, 0, 900_000).round(-2)

    # Kredi geçmişi (kategorik)
    skor_gizli = (
        0.25 * np.log(gelir / 40_000)
        + 0.03 * calisma
        - 0.6 * (borc / (gelir * 12))
        + rng.normal(0, 0.8, n)
    )
    gecmis = np.where(
        skor_gizli > 0.35, "İyi", np.where(skor_gizli > -0.35, "Orta", "Kötü")
    )

    # Gecikmiş ödeme (kategorik) - kötü geçmişte daha sık
    p_gecikme = np.select(
        [gecmis == "İyi", gecmis == "Orta", gecmis == "Kötü"], [0.10, 0.30, 0.65]
    )
    gecikme = np.where(rng.random(n) < p_gecikme, "Var", "Yok")

    # Temerrüt olasılığı (gizli gerçek model)
    yillik_gelir = gelir * 12
    kredi_gelir_orani = kredi / yillik_gelir
    borc_gelir_orani = borc / yillik_gelir
    aylik_taksit = kredi / vade * 1.35  # faiz payı dahil kabaca
    taksit_orani = aylik_taksit / gelir

    z = (
        -3.0
        + 1.4 * np.clip(taksit_orani, 0, 3)
        + 1.1 * np.clip(borc_gelir_orani, 0, 3)
        + 0.25 * np.clip(kredi_gelir_orani, 0, 8)
        + 1.0 * (gecikme == "Var")
        + np.select([gecmis == "İyi", gecmis == "Orta", gecmis == "Kötü"], [-0.6, 0.2, 1.0])
        - 0.06 * calisma
        - 0.012 * (yas - 37)
        + rng.normal(0, 0.45, n)
    )
    temerrut = (rng.random(n) < sigmoid(z)).astype(int)

    df = pd.DataFrame(
        {
            "yas": yas,
            "aylik_gelir": gelir,
            "kredi_miktari": kredi,
            "kredi_vadesi_ay": vade,
            "mevcut_borc": borc,
            "calisma_suresi_yil": calisma,
            "kredi_gecmisi": gecmis,
            "gecikmis_odeme": gecikme,
            "temerrut": temerrut,
        }
    )

    # Gerçekçi eksik veriler (~%3-5)
    for col, oran in [
        ("aylik_gelir", 0.03),
        ("mevcut_borc", 0.04),
        ("calisma_suresi_yil", 0.05),
        ("kredi_gecmisi", 0.03),
    ]:
        mask = rng.random(n) < oran
        df.loc[mask, col] = np.nan

    return df


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data = generate()
    data.to_csv(OUT, index=False)
    print(f"{len(data)} satır yazıldı -> {OUT}")
    print(f"Temerrüt oranı: {data['temerrut'].mean():.1%}")
    print("\nEksik değerler:")
    print(data.isna().sum()[lambda s: s > 0])
