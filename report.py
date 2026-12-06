"""CreditGuard AI - PDF analiz raporu üretici (reportlab).

Türkçe karakterler için matplotlib ile birlikte gelen DejaVu Sans yazı tipi
kullanılır; ek bir font dosyası gerekmez.
"""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

import charts
from model import (
    FEATURE_LABELS,
    RAW_FEATURES,
    RISK_COLORS,
    financial_ratios,
    out_of_range_warnings,
)

_FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
_REGISTERED = False


def _register_fonts() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    pdfmetrics.registerFont(TTFont("DejaVu", str(_FONT_DIR / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(_FONT_DIR / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold")
    _REGISTERED = True


def tl(v: float) -> str:
    return f"{v:,.0f} TL".replace(",", ".")


def format_input(col: str, v) -> str:
    if isinstance(v, str):
        return v
    if col == "calisma_suresi_yil":
        return f"{v:.1f} yıl"
    if col == "yas":
        return f"{v:.0f}"
    if col == "kredi_vadesi_ay":
        return f"{v:.0f} ay"
    return tl(v)


def _styles() -> dict:
    base = dict(fontName="DejaVu", textColor=colors.HexColor("#191919"), alignment=TA_LEFT)
    return {
        "title": ParagraphStyle("title", fontSize=18, leading=22, fontName="DejaVu-Bold",
                                textColor=colors.HexColor("#191919")),
        "sub": ParagraphStyle("sub", fontSize=9, leading=12, **{**base, "textColor": colors.HexColor("#666666")}),
        "h2": ParagraphStyle("h2", fontSize=12, leading=16, spaceBefore=12, spaceAfter=6, fontName="DejaVu-Bold",
                             textColor=colors.HexColor("#191919")),
        "body": ParagraphStyle("body", fontSize=9.5, leading=14, **base),
        "small": ParagraphStyle("small", fontSize=8, leading=11, **{**base, "textColor": colors.HexColor("#666666")}),
        "badge": ParagraphStyle("badge", fontSize=16, leading=20, fontName="DejaVu-Bold",
                                textColor=colors.HexColor("#191919")),
    }


def _table(data, col_widths, header: bool = True) -> Table:
    t = Table(data, colWidths=col_widths)
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "DejaVu"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#191919")),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#e7e7e7")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if header:
        style += [
            ("FONTNAME", (0, 0), (-1, 0), "DejaVu-Bold"),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f2f2f2")),
        ]
    t.setStyle(TableStyle(style))
    return t


def _png(fig, width_cm: float) -> Image:
    data = charts.fig_to_png(fig, dpi=170)
    charts.plt.close(fig)
    from reportlab.lib.utils import ImageReader

    iw, ih = ImageReader(io.BytesIO(data)).getSize()
    return Image(io.BytesIO(data), width=width_cm * cm, height=width_cm * cm * ih / iw)


def build_pdf(inputs: dict, result: dict, effects: list[dict], artifact: dict) -> bytes:
    """Tek bir başvuru için PDF analiz raporu üretir ve bayt olarak döndürür."""
    _register_fonts()
    st = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
        title="CreditGuard AI - Kredi Risk Analiz Raporu", author="CreditGuard AI",
    )
    story = []

    story.append(Paragraph("CreditGuard AI", st["title"]))
    story.append(Paragraph("Yapay Zekâ Destekli Kredi Risk Analiz Raporu", st["sub"]))
    story.append(Paragraph(datetime.now().strftime("Rapor tarihi: %d.%m.%Y %H:%M"), st["sub"]))
    story.append(Spacer(1, 10))

    # Sonuç kutusu (renk + metin birlikte)
    badge = Table(
        [[Paragraph(f"{result['risk_label']}", st["badge"]),
          Paragraph(f"Risk skoru: <b>{result['score'] * 100:.1f}</b> / 100", st["body"])]],
        colWidths=[7 * cm, 10 * cm],
    )
    badge.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), colors.HexColor(RISK_COLORS[result["risk_key"]])),
        ("BACKGROUND", (1, 0), (1, 0), colors.HexColor("#f7f7f7")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
    ]))
    story.append(badge)
    story.append(Spacer(1, 8))
    story.append(_png(charts.plot_gauge(result["score"], result["thresholds"]), 16.5))

    # Girdiler
    story.append(Paragraph("Başvuru bilgileri", st["h2"]))
    rows = [["Değişken", "Değer"]] + [
        [FEATURE_LABELS[c], format_input(c, inputs[c])] for c in RAW_FEATURES
    ]
    story.append(_table(rows, [8 * cm, 9 * cm]))

    ratios = financial_ratios(inputs)
    story.append(Paragraph("Finansal oranlar", st["h2"]))
    rrows = [["Gösterge", "Değer"],
             ["Aylık taksit (faizsiz tahmini)", tl(ratios["Aylık taksit (faizsiz tahmini)"])],
             ["Taksit / aylık gelir", f"%{ratios['Taksit / aylık gelir'] * 100:.1f}"],
             ["Mevcut borç / yıllık gelir", f"%{ratios['Mevcut borç / yıllık gelir'] * 100:.1f}"],
             ["Kredi / yıllık gelir", f"%{ratios['Kredi / yıllık gelir'] * 100:.1f}"]]
    story.append(_table(rrows, [8 * cm, 9 * cm]))

    # Etkiler
    up = [e for e in effects if e["effect"] > 0.005][:3]
    down = [e for e in effects if e["effect"] < -0.005][:3]
    block = [Paragraph("Değişkenlerin etkisi", st["h2"]),
             _png(charts.plot_effects(effects), 16.5)]
    story.append(KeepTogether(block))
    if up:
        story.append(Paragraph(
            "<b>Riski en çok artıranlar:</b> " + ", ".join(
                f"{e['label']} ({format_input(e['feature'], e['value'])}, {e['effect'] * 100:+.1f} puan)" for e in up),
            st["body"]))
    if down:
        story.append(Spacer(1, 3))
        story.append(Paragraph(
            "<b>Riski azaltanlar:</b> " + ", ".join(
                f"{e['label']} ({format_input(e['feature'], e['value'])}, {e['effect'] * 100:+.1f} puan)" for e in down),
            st["body"]))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "Etkiler, her değişkenin tek tek tipik (referans) bir değere çekilmesi durumunda skorun nasıl "
        "değişeceğini gösteren basit bir 'ya şöyle olsaydı' analizidir; kesin bir nedensellik "
        "açıklaması değildir.", st["small"]))

    warnings = out_of_range_warnings(artifact, inputs)
    if warnings:
        story.append(Paragraph("Uyarılar", st["h2"]))
        for w in warnings:
            story.append(Paragraph("• " + w, st["body"]))

    # Model bilgisi
    m = artifact["metrics"][artifact["model_name"]]
    story.append(Paragraph("Model bilgisi", st["h2"]))
    mrows = [["Model", artifact["model_name"]],
             ["Test ROC-AUC", f"{m['roc_auc']:.3f}"],
             ["Test Recall / Precision", f"{m['recall']:.2f} / {m['precision']:.2f}"],
             ["Eğitim tarihi", artifact["trained_at"]]]
    story.append(_table(mrows, [8 * cm, 9 * cm], header=False))

    story.append(Spacer(1, 14))
    story.append(Paragraph(
        "<b>Önemli not:</b> CreditGuard AI eğitim ve portföy amaçlı bir risk tahmin aracıdır ve sentetik "
        "veriyle eğitilmiştir. Risk skoru kalibre edilmiş bir temerrüt olasılığı değildir. Gerçek kredi "
        "başvurularında tek başına karar verici olarak kullanılmamalıdır.", st["small"]))

    doc.build(story)
    return buf.getvalue()
