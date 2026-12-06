"""CreditGuard AI - sunum PDF'i üretici.

Kullanım:
    python make_presentation.py

Önce `python train.py` çalıştırılmış olmalıdır. Sayılar ve grafikler
eğitilmiş modelden ve assets/ klasöründen otomatik alınır; içeriği değiştirmek
için aşağıdaki slayt fonksiyonlarını düzenleyip yeniden çalıştırın.
"""
from pathlib import Path

import charts
from model import ASSETS_DIR, BASE_DIR, RISK_COLORS, RISK_THRESHOLDS, explain_prediction, load_artifact, predict_one
from report import _register_fonts, tl
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from reportlab.platypus import Frame, Paragraph, Spacer, Table, TableStyle

OUT = BASE_DIR / "CreditGuard_AI_Sunum.pdf"
W, H = 33.867 * cm, 19.05 * cm  # 16:9
INK = colors.HexColor("#191919")
INK2 = colors.HexColor("#666666")
BLUE = colors.HexColor("#257de0")
LIGHT = colors.HexColor("#f2f6fc")
MARGIN = 2 * cm

BODY = ParagraphStyle("body", fontName="DejaVu", fontSize=16, leading=25, textColor=INK, leftIndent=16,
                      bulletIndent=0, spaceAfter=6)
SMALL = ParagraphStyle("small", fontName="DejaVu", fontSize=12, leading=18, textColor=INK2)


def base(c, title, n):
    c.setFillColor(colors.white)
    c.rect(0, 0, W, H, fill=1, stroke=0)
    c.setFillColor(BLUE)
    c.rect(0, H - 0.45 * cm, W, 0.45 * cm, fill=1, stroke=0)
    c.setFillColor(INK)
    c.setFont("DejaVu-Bold", 26)
    c.drawString(MARGIN, H - 2.7 * cm, title)
    c.setFont("DejaVu", 9)
    c.setFillColor(INK2)
    c.drawString(MARGIN, 0.8 * cm, "CreditGuard AI · Eğitim ve portföy amaçlı bir risk tahmin aracıdır")
    c.drawRightString(W - MARGIN, 0.8 * cm, str(n))


def bullets(c, items, x, y_top, w, h):
    flow = [Paragraph(t, BODY, bulletText="•") for t in items]
    Frame(x, y_top - h, w, h, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0).addFromList(flow, c)


def para(c, text, x, y_top, w, h, style=SMALL):
    Frame(x, y_top - h, w, h, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0).addFromList(
        [Paragraph(text, style)], c)


def image(c, path, x, y_bottom, w, h):
    c.drawImage(str(path), x, y_bottom, width=w, height=h, preserveAspectRatio=True, anchor="c", mask="auto")


def table(c, data, x, y_top, col_widths, font=13, header=True):
    t = Table(data, colWidths=col_widths)
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "DejaVu"),
        ("FONTSIZE", (0, 0), (-1, -1), font),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#e7e7e7")),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]
    if header:
        style += [("FONTNAME", (0, 0), (-1, 0), "DejaVu-Bold"), ("BACKGROUND", (0, 0), (-1, 0), LIGHT)]
    t.setStyle(TableStyle(style))
    _, th = t.wrapOn(c, sum(col_widths), 100 * cm)
    t.drawOn(c, x, y_top - th)
    return th


def main():
    _register_fonts()
    art = load_artifact()
    best = art["model_name"]
    metrics = art["metrics"]
    bm = metrics[best]
    bands = art["bands"]
    thr = RISK_THRESHOLDS

    # Örnek başvuru (proje tanımındaki örnek)
    example = {"yas": 28, "aylik_gelir": 45000.0, "kredi_miktari": 120000.0, "kredi_vadesi_ay": 36,
               "mevcut_borc": 35000.0, "calisma_suresi_yil": 4.0, "kredi_gecmisi": "İyi", "gecikmis_odeme": "Var"}
    res = predict_one(art, example)
    eff = explain_prediction(art, example)

    c = canvas.Canvas(str(OUT), pagesize=(W, H))
    c.setTitle("CreditGuard AI - Sunum")
    c.setAuthor("CreditGuard AI")
    n = 0

    # 1) Kapak
    n += 1
    c.setFillColor(BLUE)
    c.rect(0, 0, W, H, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("DejaVu-Bold", 48)
    c.drawString(MARGIN + 0.5 * cm, H / 2 + 1.5 * cm, "CreditGuard AI")
    c.setFont("DejaVu", 22)
    c.drawString(MARGIN + 0.5 * cm, H / 2 - 0.3 * cm, "Yapay Zekâ Destekli Kredi Risk Analiz Sistemi")
    c.setFont("DejaVu", 14)
    c.drawString(MARGIN + 0.5 * cm, H / 2 - 2.2 * cm, "Python · Makine Öğrenmesi · Streamlit · PDF Raporlama")
    c.setFont("DejaVu", 11)
    c.drawString(MARGIN + 0.5 * cm, 1.2 * cm, "Eğitim ve portföy amaçlı proje · Sentetik veri")
    c.showPage()

    # 2) Amaç
    n += 1
    base(c, "Projenin amacı", n)
    bullets(c, [
        "Bir kişinin finansal bilgilerinden <b>kredi geri ödeme riskini</b> tahmin etmek",
        "Sonuç: <b>Düşük</b>, <b>Orta</b> veya <b>Yüksek</b> risk sınıfı + 0–100 risk skoru",
        "Sadece bir tahmin dosyası değil: veri analizi, model karşılaştırması, web arayüzü, grafikler ve PDF rapor",
        "Önceki proje (Veri Analiz Asistanı) veri işleme ve raporlamaya odaklanmıştı; bu projede <b>sınıflandırma ve model değerlendirme</b> öne çıkıyor",
    ], MARGIN, H - 4.0 * cm, 16 * cm, 12 * cm)
    x0 = 20.5 * cm
    c.setFillColor(LIGHT)
    c.roundRect(x0 - 0.6 * cm, 3.0 * cm, 12.2 * cm, 11.6 * cm, 10, fill=1, stroke=0)
    c.setFillColor(INK)
    c.setFont("DejaVu-Bold", 14)
    c.drawString(x0, 13.5 * cm, "Örnek başvuru")
    table(c, [["Yaş", "28"], ["Aylık gelir", "45.000 TL"], ["Kredi miktarı", "120.000 TL"], ["Mevcut borç", "35.000 TL"],
              ["Çalışma süresi", "4 yıl"], ["Kredi geçmişi", "İyi"], ["Gecikmiş ödeme", "Var"]],
          x0, 13.0 * cm, [5.2 * cm, 5.4 * cm], font=12, header=False)
    c.setFillColor(colors.HexColor(RISK_COLORS[res["risk_key"]]))
    c.roundRect(x0, 3.4 * cm, 10.8 * cm, 1.6 * cm, 6, fill=1, stroke=0)
    c.setFillColor(INK)
    c.setFont("DejaVu-Bold", 15)
    c.drawString(x0 + 0.5 * cm, 3.95 * cm, f"{res['risk_label']} · skor {res['score'] * 100:.1f}/100")
    c.showPage()

    # 3) Sistem akışı
    n += 1
    base(c, "Sistem akışı", n)
    steps = [("1", "Veri seti", "Temizleme,\neksik veri,\nkategorik\ndönüşüm"),
             ("2", "ML modelleri", "Logistic\nRegression,\nRandom Forest,\nXGBoost / GB"),
             ("3", "Değerlendirme", "Accuracy,\nPrecision, Recall,\nF1, ROC-AUC,\nkarışıklık\nmatrisi"),
             ("4", "Risk sınıfı", "Düşük,\nOrta,\nYüksek"),
             ("5", "Arayüz", "Streamlit formu\nve sonuç ekranı"),
             ("6", "Grafikler", "Risk dağılımı,\nmodel başarısı,\ndeğişken etkisi"),
             ("7", "PDF rapor", "Tek tıkla\nanaliz raporu")]
    bw, gap = 4.0 * cm, 0.3 * cm
    x = MARGIN
    for num, head, desc in steps:
        c.setFillColor(LIGHT)
        c.roundRect(x, 5.0 * cm, bw, 8.2 * cm, 8, fill=1, stroke=0)
        c.setFillColor(BLUE)
        c.circle(x + 0.85 * cm, 12.0 * cm, 0.5 * cm, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.setFont("DejaVu-Bold", 12)
        c.drawCentredString(x + 0.85 * cm, 11.85 * cm, num)
        c.setFillColor(INK)
        c.setFont("DejaVu-Bold", 11.5)
        c.drawString(x + 0.3 * cm, 10.7 * cm, head)
        c.setFont("DejaVu", 10)
        for i, line in enumerate(desc.split("\n")):
            c.drawString(x + 0.3 * cm, 9.7 * cm - i * 0.62 * cm, line)
        x += bw + gap
    para(c, "Dosyalar: <b>generate_data.py</b> → <b>train.py</b> (model.py kullanır) → <b>models/credit_model.pkl</b> → <b>app.py</b> (report.py ile PDF)",
         MARGIN, 3.8 * cm, 28 * cm, 1.5 * cm)
    c.showPage()

    # 4) Veri
    cr = art["clean_report"]
    n += 1
    base(c, "Veri seti ve ön işleme", n)
    bullets(c, [
        f"<b>{cr['son_satir']:,}</b> sentetik kredi başvurusu".replace(",", "."),
        f"Temerrüt oranı <b>%{art['default_rate'] * 100:.1f}</b> → sınıflar dengesiz, ağırlıklandırma kullanıldı",
        "Eksik değerler (gelir, borç, çalışma süresi, kredi geçmişi) pipeline içinde doldurulur: veri sızıntısı yok",
        "Kategorik değişkenler One-Hot, sayısal değişkenler ölçeklendi",
        "Türetilen oranlar: borç/gelir, kredi/gelir, taksit/gelir",
    ], MARGIN, H - 4.0 * cm, 13.5 * cm, 12 * cm)
    image(c, ASSETS_DIR / "04_kategorik_temerrut.png", 16.5 * cm, 4.0 * cm, 15.4 * cm, 11 * cm)
    c.showPage()

    # 5) Model karşılaştırması
    n += 1
    base(c, "Model karşılaştırması", n)
    image(c, ASSETS_DIR / "07_model_karsilastirma.png", MARGIN, 3.2 * cm, 17.5 * cm, 12.5 * cm)
    rows = [["Model", "CV AUC", "Test AUC", "Recall"]] + [
        [k, f"{v['cv_roc_auc_mean']:.3f}", f"{v['roc_auc']:.3f}", f"{v['recall']:.2f}"] for k, v in metrics.items()]
    th = table(c, rows, 20.5 * cm, H - 4.2 * cm, [4.6 * cm, 2.3 * cm, 2.5 * cm, 2.0 * cm], font=11)
    para(c, f"Seçilen model: <b>{best}</b> (eğitim verisinde 5 katlı çapraz doğrulama ROC-AUC en yüksek). "
            "Test seti seçimde kullanılmadı.", 20.5 * cm, H - 4.2 * cm - th - 0.8 * cm, 11.4 * cm, 3 * cm, SMALL)
    if not art.get("has_xgboost", False):
        para(c, "Not: Eğitim ortamında XGBoost kurulu olmadığından üçüncü model Gradient Boosting'dir.",
             20.5 * cm, 6.0 * cm, 11.4 * cm, 2 * cm, SMALL)
    c.showPage()

    # 6) ROC ve karışıklık matrisi
    n += 1
    base(c, "ROC eğrileri ve karışıklık matrisi", n)
    image(c, ASSETS_DIR / "08_roc_egrileri.png", MARGIN, 3.0 * cm, 14.5 * cm, 12.6 * cm)
    image(c, ASSETS_DIR / "09_karisiklik_matrisi.png", 17.5 * cm, 6.0 * cm, 8.2 * cm, 9.6 * cm)
    para(c, f"{best}: Recall <b>{bm['recall']:.2f}</b> · Precision <b>{bm['precision']:.2f}</b> · "
            f"ROC-AUC <b>{bm['roc_auc']:.3f}</b>. Temerrütlerin çoğu yakalanıyor, karşılığında yanlış alarm "
            "oranı yüksek (dengesiz veride beklenen bir denge).", 17.5 * cm, 5.4 * cm, 14.3 * cm, 3 * cm, SMALL)
    c.showPage()

    # 7) Risk sınıfları
    n += 1
    base(c, "Risk sınıflandırması", n)
    image(c, ASSETS_DIR / "11_risk_sinifi_dagilimi.png", MARGIN, 3.2 * cm, 16 * cm, 12.3 * cm)
    bullets(c, [
        f"<b>Düşük</b>: skor &lt; {thr['low']:.2f} → gerçek temerrüt %{bands['low']['default_rate'] * 100:.1f}",
        f"<b>Orta</b>: {thr['low']:.2f}–{thr['high']:.2f} → %{bands['mid']['default_rate'] * 100:.1f}",
        f"<b>Yüksek</b>: skor ≥ {thr['high']:.2f} → %{bands['high']['default_rate'] * 100:.1f}",
        "Sınıflar yukarı çıktıkça gerçek temerrüt oranı artıyor: sınıflandırma tutarlı",
    ], 19.5 * cm, H - 4.2 * cm, 12.4 * cm, 8.5 * cm)
    para(c, "Skor kalibre edilmiş bir olasılık değil, modelin sıralama skorudur.", 19.5 * cm, 5.2 * cm, 12.4 * cm, 2 * cm)
    c.showPage()

    # 8) Değişken önemi
    n += 1
    base(c, "Hangi değişkenler belirleyici?", n)
    image(c, ASSETS_DIR / "12_degisken_onemi.png", MARGIN, 3.2 * cm, 17 * cm, 12.3 * cm)
    top = art["importance"]
    bullets(c, [
        f"En etkili: <b>{top[0]['label']}</b> ve <b>{top[1]['label']}</b>",
        "Gelir, kredi miktarı ve vade ikinci grupta; yaş en az etkili",
        "Veri sentetik olduğundan bu ilişkiler veri üretiminde bilerek kurulmuştur; gerçek veride sıralama farklı olabilir",
    ], 20.5 * cm, H - 4.2 * cm, 11.4 * cm, 9 * cm)
    c.showPage()

    # 9) Uygulama
    n += 1
    base(c, "Uygulama ve PDF rapor", n)
    fig = charts.plot_gauge(res["score"], res["thresholds"])
    gp = ASSETS_DIR / "_ornek_gauge.png"
    charts.save(fig, gp)
    fig = charts.plot_effects(eff)
    ep = ASSETS_DIR / "_ornek_etki.png"
    charts.save(fig, ep)
    bullets(c, [
        "Form: yaş, gelir, kredi, borç, çalışma süresi, geçmiş, gecikme",
        "Girdi doğrulama ve eğitim aralığı dışı uyarısı",
        "Sonuç: risk sınıfı, skor, finansal oranlar, değişken etkileri",
        "Tek tıkla PDF analiz raporu",
    ], MARGIN, H - 4.0 * cm, 12 * cm, 12 * cm)
    image(c, gp, 15 * cm, 11.5 * cm, 17 * cm, 4.2 * cm)
    image(c, ep, 15 * cm, 3.0 * cm, 17 * cm, 8.4 * cm)
    c.showPage()
    gp.unlink(missing_ok=True)
    ep.unlink(missing_ok=True)

    # 10) Sınırlılıklar
    n += 1
    base(c, "Sınırlılıklar ve sonraki adımlar", n)
    c.setFillColor(INK)
    c.setFont("DejaVu-Bold", 16)
    c.drawString(MARGIN, H - 4.2 * cm, "Sınırlılıklar")
    bullets(c, [
        "Veri sentetik: metrikler gerçek dünya başarısını göstermez",
        "Skor kalibre edilmemiş; yüzde olasılık olarak yorumlanmamalı",
        "Hiperparametre optimizasyonu yapılmadı",
        "Gerçek kullanımda adalet (fairness) ve mevzuat değerlendirmesi gerekir",
    ], MARGIN, H - 4.8 * cm, 14 * cm, 10 * cm)
    c.setFont("DejaVu-Bold", 16)
    c.drawString(17.5 * cm, H - 4.2 * cm, "Sonraki adımlar")
    bullets(c, [
        "Açık bir gerçek veri setiyle denemek (örn. UCI German Credit)",
        "Olasılık kalibrasyonu ve SHAP ile açıklanabilirlik",
        "Hiperparametre araması",
        "Streamlit Community Cloud ile yayınlamak",
    ], 17.5 * cm, H - 4.8 * cm, 14 * cm, 10 * cm)
    c.showPage()

    c.save()
    print(f"Sunum yazıldı: {OUT} ({n} slayt)")


if __name__ == "__main__":
    main()
