"""Synthetic invoice generator (Pillow) with known ground truth.

EVERYTHING here is fabricated: vendors, customers, items and amounts are invented and no
real document or personal data is used. Synthetic pages are *easier* than real scans
(perfect fonts, no stains/folds/stamps, simple layouts), so scores measured on them are an
upper-bound-ish sanity check, not an estimate of real-world accuracy.
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_DIR_CANDIDATES = (Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts/truetype/liberation"))
FONTS = {
    "dejavu-sans": ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
    "liberation-sans": ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"),
    "liberation-serif": ("LiberationSerif-Regular.ttf", "LiberationSerif-Bold.ttf"),
    "dejavu-mono": ("DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf"),
}
LAYOUTS = ("classic", "receipt", "modern", "german")
CONDITIONS = ("clean", "rotated", "noisy", "low_contrast", "low_res")

VENDORS = [
    "Bluebird Supplies Ltd",
    "Maple Finch Studio",
    "Cobalt Freight Co",
    "Harbor Light Bakery",
    "Quillon Office Goods",
    "Tessera Print Works",
    "Juniper Hill Cafe",
    "Orbit Cycle Repair",
]
ITEMS = [
    "Printer paper A4",
    "Ink cartridge black",
    "Consulting hours",
    "Delivery fee",
    "Coffee beans 1kg",
    "Desk lamp",
    "Notebook set",
    "Website hosting",
    "Bicycle tyre",
    "Sourdough loaf",
    "Label roll",
    "Shipping crate",
    "Design review",
    "Cleaning service",
    "Stapler",
]
CUSTOMER = "Example Customer Inc."


@dataclass
class SynthDoc:
    png: bytes
    truth: dict[str, object]
    text: str  # ground-truth text in reading order, whitespace-normalised
    meta: dict[str, object] = field(default_factory=dict)


def _font(name: str, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    regular, bold_file = FONTS[name]
    for base in FONT_DIR_CANDIDATES:
        path = base / (bold_file if bold else regular)
        if path.exists():
            return ImageFont.truetype(str(path), size)
    raise FileNotFoundError(f"font {name} not installed (apt-get install fonts-dejavu fonts-liberation)")


def fmt_money(value: Decimal, locale: str) -> str:
    text = f"{abs(value):,.2f}"
    if locale == "de_DE":
        text = text.replace(",", "_").replace(".", ",").replace("_", ".")
    return f"-{text}" if value < 0 else text


def fmt_date(d: date, layout: str) -> str:
    if layout == "classic" or layout == "receipt":
        return d.strftime("%m/%d/%Y")
    if layout == "modern":
        return f"{d.day} {d.strftime('%B %Y')}"
    return d.strftime("%d.%m.%Y")


class _Page:
    def __init__(self, size: tuple[int, int], font_name: str, base: int) -> None:
        self.img = Image.new("L", size, 255)
        self.draw = ImageDraw.Draw(self.img)
        self.font = _font(font_name, base)
        self.bold = _font(font_name, base, bold=True)
        self.big = _font(font_name, int(base * 1.5), bold=True)
        self.lines: list[str] = []

    def row(
        self, y: int, cells: list[tuple[str, int, str]], font: ImageFont.FreeTypeFont | None = None
    ) -> None:
        """cells: (text, x, align) with align 'l' | 'r' | 'c'. Records the row as one text line."""
        f = font or self.font
        for text, x, align in cells:
            width = self.draw.textlength(text, font=f)
            left = x - width if align == "r" else x - width / 2 if align == "c" else x
            self.draw.text((left, y), text, font=f, fill=0)
        self.lines.append(" ".join(c[0] for c in cells))


@dataclass
class _Item:
    description: str
    quantity: Decimal
    unit_price: Decimal
    amount: Decimal


@dataclass
class _Content:
    layout: str
    locale: str
    symbol: str
    vendor: str
    inv_no: str
    d: date
    items: list[_Item]
    subtotal: Decimal
    tax: Decimal | None
    rate: Decimal
    total: Decimal


def _money_truth(d: dict[str, Decimal | None]) -> dict[str, str | None]:
    return {k: (str(v) if v is not None else None) for k, v in d.items()}


def generate_document(seed: int, layout: str, condition: str) -> SynthDoc:
    rng = random.Random(f"{seed}-{layout}")  # noqa: S311 # nosec B311 - deterministic test data, not crypto  # content depends on (seed, layout) only, not condition
    locale = {"classic": "en_US", "receipt": "en_US", "modern": "en_GB", "german": "de_DE"}[layout]
    symbol = {"classic": "$", "receipt": "$", "modern": "£", "german": "€"}[layout]
    currency = {"$": "USD", "£": "GBP", "€": "EUR"}[symbol]
    vendor = rng.choice(VENDORS)
    inv_no = {
        "classic": f"INV-{rng.randint(2023, 2025)}-{rng.randint(1, 9999):04d}",
        "receipt": f"{rng.randint(1, 99999):05d}",
        "modern": f"INV{rng.randint(1000, 99999)}",
        "german": f"{rng.randint(2023, 2025)}-{rng.randint(1, 9999):04d}",
    }[layout]
    d = date(rng.randint(2023, 2025), rng.randint(1, 12), rng.randint(1, 28))
    items: list[_Item] = []
    for desc in rng.sample(ITEMS, rng.randint(3, 7)):
        qty = Decimal(rng.randint(1, 9))
        unit = Decimal(rng.randint(150, 9900)) / 100
        items.append(_Item(desc, qty, unit, qty * unit))
    if layout == "classic" and rng.random() < 0.3:
        items.append(_Item("Loyalty credit", Decimal(1), Decimal("-5.00"), Decimal("-5.00")))
    subtotal = sum((i.amount for i in items), Decimal(0))
    rate = (
        Decimal(0)
        if (layout == "classic" and rng.random() < 0.2)
        else rng.choice([Decimal(5), Decimal(10), Decimal(20)])
    )
    tax: Decimal | None = (subtotal * rate / 100).quantize(Decimal("0.01"), ROUND_HALF_UP) if rate else None
    total = subtotal + (tax or Decimal(0))
    font_name = (
        "dejavu-mono"
        if layout == "receipt"
        else rng.choice(["dejavu-sans", "liberation-sans", "liberation-serif"])
    )
    content = _Content(layout, locale, symbol, vendor, inv_no, d, items, subtotal, tax, rate, total)
    page = _draw(content, font_name)
    img, dpi = _apply_condition(page.img, condition, random.Random(f"{seed}-{layout}-{condition}"))  # noqa: S311 # nosec B311
    buf = io.BytesIO()
    img.save(buf, format="PNG", dpi=(dpi, dpi))
    truth: dict[str, object] = {
        "invoice_number": inv_no,
        "invoice_date": d.isoformat(),
        "vendor": vendor,
        "currency": currency,
        **_money_truth({"subtotal": subtotal, "tax": tax, "total": total}),
        "line_items": [
            {"description": i.description, "quantity": str(i.quantity), "amount": str(i.amount)}
            for i in items
        ],
    }
    text = " ".join(" ".join(page.lines).split())
    meta = {
        "layout": layout,
        "condition": condition,
        "seed": seed,
        "font": font_name,
        "locale": locale,
        "dpi": dpi,
    }
    return SynthDoc(png=buf.getvalue(), truth=truth, text=text, meta=meta)


def _draw(c: _Content, font_name: str) -> _Page:
    layout, locale, symbol, vendor, inv_no = c.layout, c.locale, c.symbol, c.vendor, c.inv_no
    d, items, subtotal, tax, rate, total = c.d, c.items, c.subtotal, c.tax, c.rate, c.total

    def m(v: Decimal) -> str:
        return fmt_money(v, locale)

    sym_after = layout == "german"

    def money(v: Decimal) -> str:
        return f"{m(v)} {symbol}" if sym_after else f"{symbol}{m(v)}"

    if layout == "receipt":
        p = _Page((820, 420 + 50 * len(items)), font_name, 28)
        p.row(30, [(vendor, 410, "c")], p.bold)
        p.row(80, [(f"Receipt #: {inv_no}", 410, "c")])
        p.row(125, [(f"Date: {fmt_date(d, layout)}", 410, "c")])
        p.row(190, [("Item", 40, "l"), ("Qty", 560, "r"), ("Price", 780, "r")], p.bold)
        y = 240
        for i in items:
            p.row(y, [(i.description, 40, "l"), (str(i.quantity), 560, "r"), (m(i.amount), 780, "r")])
            y += 50
        y += 20
        p.row(y, [("Subtotal", 40, "l"), (m(subtotal), 780, "r")])
        if tax is not None:
            y += 45
            p.row(y, [(f"Tax ({rate}%)", 40, "l"), (m(tax), 780, "r")])
        y += 45
        p.row(y, [("Total", 40, "l"), (money(total), 780, "r")], p.bold)
        return p
    p = _Page((1654, 2339), font_name, 32)
    labels = {
        "classic": (
            "INVOICE",
            "Invoice No:",
            "Date:",
            ["Description", "Qty", "Unit Price", "Amount"],
            "Subtotal",
            f"Tax ({rate}%)",
            "Total",
        ),
        "modern": (
            "Invoice",
            "Invoice #",
            "Issue date:",
            ["Item Description", "Qty", "Rate", "Amount"],
            "Subtotal",
            f"VAT ({rate}%)",
            "Amount due",
        ),
        "german": (
            "Rechnung",
            "Rechnung Nr:",
            "Datum:",
            ["Beschreibung", "Menge", "Einzelpreis", "Betrag"],
            "Zwischensumme",
            f"MwSt ({rate}%)",
            "Gesamtbetrag",
        ),
    }[layout]
    title, l_no, l_date, header, l_sub, l_tax, l_tot = labels
    if layout == "classic":
        p.row(100, [(vendor, 120, "l")], p.big)
        p.row(110, [(title, 1534, "r")], p.bold)
        p.row(220, [(f"{l_no} {inv_no}", 120, "l")])
        p.row(270, [(f"{l_date} {fmt_date(d, layout)}", 120, "l")])
        p.row(320, [(f"Bill To: {CUSTOMER}", 120, "l")])
    elif layout == "modern":
        p.row(100, [(title, 120, "l")], p.big)
        p.row(210, [(f"From: {vendor}", 120, "l")])
        p.row(270, [(f"{l_no} {inv_no}", 120, "l")])
        p.row(320, [(f"{l_date} {fmt_date(d, layout)}", 120, "l")])
        p.row(370, [(f"Bill To: {CUSTOMER}", 120, "l")])
    else:
        p.row(100, [(vendor, 120, "l")], p.big)
        p.row(220, [(f"{title} {l_no[len(title) + 1 :]} {inv_no}", 120, "l")])
        p.row(270, [(f"{l_date} {fmt_date(d, layout)}", 120, "l")])
        p.row(320, [(f"Rechnung an: {CUSTOMER}", 120, "l")])
    y0 = 480
    p.row(
        y0,
        [(header[0], 120, "l"), (header[1], 950, "r"), (header[2], 1250, "r"), (header[3], 1534, "r")],
        p.bold,
    )
    y = y0 + 65
    for i in items:
        p.row(
            y,
            [
                (i.description, 120, "l"),
                (str(i.quantity), 950, "r"),
                (m(i.unit_price), 1250, "r"),
                (m(i.amount), 1534, "r"),
            ],
        )
        y += 55
    y += 40
    p.row(y, [(l_sub, 1000, "l"), (money(subtotal), 1534, "r")])
    if tax is not None:
        y += 55
        p.row(y, [(l_tax, 1000, "l"), (money(tax), 1534, "r")])
    y += 55
    p.row(y, [(l_tot, 1000, "l"), (money(total), 1534, "r")], p.bold)
    p.img = p.img.crop((0, 0, p.img.width, y + 200))  # trim empty page: halves OCR time
    return p


def _apply_condition(img: Image.Image, condition: str, rng: random.Random) -> tuple[Image.Image, int]:
    dpi = 200
    if condition == "rotated":
        img = img.rotate(
            rng.choice([-1, 1]) * rng.uniform(2.0, 6.0), resample=Image.Resampling.BICUBIC, fillcolor=255
        )
    elif condition == "noisy":
        arr = np.asarray(img.filter(ImageFilter.GaussianBlur(0.8)), dtype=np.float64)
        gen = np.random.default_rng(rng.randint(0, 2**32 - 1))
        arr = arr + gen.normal(0, 25, arr.shape)
        speckle = gen.random(arr.shape)
        arr[speckle < 0.002] = 0
        arr[speckle > 0.998] = 255
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    elif condition == "low_contrast":
        gen = np.random.default_rng(rng.randint(0, 2**32 - 1))
        arr = 120 + np.asarray(img, dtype=np.float64) * (70 / 255) + gen.normal(0, 4, img.size[::-1])
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    elif condition == "low_res":
        img = img.resize((img.width // 2, img.height // 2), Image.Resampling.LANCZOS)
        dpi = 100
    return img, dpi
