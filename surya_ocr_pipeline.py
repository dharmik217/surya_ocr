from __future__ import annotations

# ── Standard library ──────────────────────────────────────────────────────────
import argparse
import csv
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, List

# ── PIL ───────────────────────────────────────────────────────────────────────
from PIL import Image

# ── Surya OCR — direct top-level imports ─────────────────────────────────────
from surya.ocr import run_ocr
from surya.model.detection.model       import load_model     as load_det_model
from surya.model.detection.model       import load_processor as load_det_processor
from surya.model.recognition.model     import load_model     as load_rec_model
from surya.model.recognition.processor import load_processor as load_rec_processor


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  1. PDF → PIL IMAGES
# ╚══════════════════════════════════════════════════════════════════════════════
def pdf_to_images(pdf_path: str, dpi: int = 200) -> List[Image.Image]:
    """
    Convert every page of *pdf_path* to a PIL RGB Image.
    Tries pdf2image first (requires poppler on PATH).
    Falls back to pypdfium2 (pure-Python, no extra binary needed).
    """
    try:
        from pdf2image import convert_from_path
        pages = convert_from_path(pdf_path, dpi=dpi)
        return [p.convert("RGB") for p in pages]
    except Exception:
        pass

    try:
        import pypdfium2 as pdfium
        pdf   = pdfium.PdfDocument(pdf_path)
        scale = dpi / 72
        images = []
        for i in range(len(pdf)):
            bitmap = pdf[i].render(scale=scale)
            images.append(bitmap.to_pil().convert("RGB"))
        return images
    except Exception as exc:
        raise RuntimeError(
            "Cannot convert PDF → images.\n"
            "Install one of:\n"
            "  pip install pdf2image   (+ poppler on PATH)\n"
            "  pip install pypdfium2\n"
            f"Original error: {exc}"
        ) from exc


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  2. SURYA OCR ENGINE
# ╚══════════════════════════════════════════════════════════════════════════════
class SuryaEngine:
    """Loads the four Surya models once and exposes a simple ocr(images) method."""

    def __init__(self, langs: List[str] | None = None):
        self.langs = langs or ["en"]
        print("[Surya] Loading detection & recognition models …")
        self.det_model     = load_det_model()
        self.det_processor = load_det_processor()
        self.rec_model     = load_rec_model()
        self.rec_processor = load_rec_processor()
        print("[Surya] Models ready.\n")

    def ocr(self, images: List[Image.Image]) -> List[dict]:
        langs_per_image = [self.langs] * len(images)
        results = run_ocr(
            images, langs_per_image,
            self.det_model, self.det_processor,
            self.rec_model, self.rec_processor,
        )
        pages = []
        for page_idx, result in enumerate(results):
            text_lines = []
            for line in result.text_lines:
                bbox = list(line.bbox) if hasattr(line, "bbox") else [0, 0, 0, 0]
                text_lines.append({
                    "text":       line.text,
                    "bbox":       bbox,
                    "confidence": round(line.confidence, 4),
                })
            pages.append({"page": page_idx, "text_lines": text_lines})
        return pages


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  3. HELPER UTILITIES
# ╚══════════════════════════════════════════════════════════════════════════════

def _build_text_and_elements(pages: List[dict]) -> tuple[str, List[dict]]:
    """Turn Surya page list into flat text + spatial element list."""
    lines:    List[str]  = []
    elements: List[dict] = []
    for page in pages:
        if not isinstance(page, dict):
            continue
        for tl in page.get("text_lines", []):
            txt = tl.get("text", "").strip()
            if not txt:
                continue
            bbox = tl.get("bbox", [0, 0, 0, 0])
            x, y, x1, y1 = bbox if len(bbox) == 4 else (0, 0, 0, 0)
            elements.append({"text": txt, "x": x, "y": y, "x1": x1, "y1": y1,
                              "page": page.get("page", 0)})
            lines.append(txt)
    return "\n".join(lines), elements


# ── Date formatting ───────────────────────────────────────────────────────────
_MONTHS = {
    "jan":"01","feb":"02","mar":"03","apr":"04",
    "may":"05","jun":"06","jul":"07","aug":"08",
    "sep":"09","oct":"10","nov":"11","dec":"12",
}
_DATE_FMTS = (
    "%m/%d/%Y", "%m-%d-%Y", "%d/%m/%Y", "%Y-%m-%d",
    "%m/%d/%y", "%d-%b-%Y", "%d/%b/%Y", "%d%b%Y", "%d %b %Y",
)

def _fmt_date(raw: str) -> str:
    if not raw:
        return ""
    raw = raw.strip()
    m = re.match(r"(\d{1,2})[-/ ]([A-Za-z]{3})[-/ ](\d{4})", raw)
    if m:
        mon = _MONTHS.get(m.group(2).lower())
        if mon:
            return f"{m.group(3)}-{mon}-{int(m.group(1)):02d}"
    m = re.match(r"(\d{2})([A-Za-z]{3})(\d{4})", raw)
    if m:
        mon = _MONTHS.get(m.group(2).lower())
        if mon:
            return f"{m.group(3)}-{mon}-{m.group(1)}"
    for fmt in _DATE_FMTS:
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return ""


# ── Phone / State / Country ───────────────────────────────────────────────────
def _fmt_phone(s: str) -> str:
    digits = "".join(filter(str.isdigit, s))
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    return digits

_STATE_NAMES = {
    "alabama":"AL","alaska":"AK","arizona":"AZ","arkansas":"AR","california":"CA",
    "colorado":"CO","connecticut":"CT","delaware":"DE","florida":"FL","georgia":"GA",
    "hawaii":"HI","idaho":"ID","illinois":"IL","indiana":"IN","iowa":"IA",
    "kansas":"KS","kentucky":"KY","louisiana":"LA","maine":"ME","maryland":"MD",
    "massachusetts":"MA","michigan":"MI","minnesota":"MN","mississippi":"MS",
    "missouri":"MO","montana":"MT","nebraska":"NE","nevada":"NV","new hampshire":"NH",
    "new jersey":"NJ","new mexico":"NM","new york":"NY","north carolina":"NC",
    "north dakota":"ND","ohio":"OH","oklahoma":"OK","oregon":"OR",
    "pennsylvania":"PA","rhode island":"RI","south carolina":"SC","south dakota":"SD",
    "tennessee":"TN","texas":"TX","utah":"UT","vermont":"VT","virginia":"VA",
    "washington":"WA","west virginia":"WV","wisconsin":"WI","wyoming":"WY",
}

def _fmt_state(s: str) -> str:
    s = s.strip()
    if s.lower() in _STATE_NAMES:
        return _STATE_NAMES[s.lower()]
    return s[:2].upper() if len(s) >= 2 else s.upper()

def _fmt_country(s: str) -> str:
    s = s.strip().lower()
    if s in ("united states", "united states of america", "us", "usa"):
        return "US"
    return s[:2].upper() if len(s) >= 2 else ""


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  4. ADDRESS EXTRACTION
# ╚══════════════════════════════════════════════════════════════════════════════
_LABEL_RE = re.compile(
    r"^(ship\s*to|bill\s*to|sold\s*to|vendor|supplier\s*address"
    r"|invoice\s*address|delivery\s*address)\s*[:\-]?\s*$",
    re.IGNORECASE,
)

# FIX 12 & 4: patterns that should never be the address "name" field
_BAD_ADDR_NAME_RE = re.compile(
    r"^(\d+\s+\w"                        # street address — starts with number
    r"|Order\s+No\.?"                    # order number line
    r"|PO[-\s]?\d"                       # PO number line
    r"|REPRINT|COPY|DRAFT|VOID|SAMPLE"   # watermark words
    r")",
    re.IGNORECASE,
)

def _parse_addr_lines(lines: List[str]) -> dict:
    addr = {"name":"","address1":"","address2":"","city":"","state":"","zip":"","country":""}
    usable = [l for l in lines if l and not _LABEL_RE.match(l)]
    if not usable:
        return addr

    # FIX 4 & 12: if first line is a bad name token, push it to address1 instead
    first = usable[0]
    if _BAD_ADDR_NAME_RE.match(first):
        addr["address1"] = first[:60]
        usable = usable[1:]
    else:
        addr["name"] = first[:80]
        usable = usable[1:]

    for line in usable:
        m = re.search(r"^([\w\s\.]+)[,\s]+([A-Za-z]{2})\s+(\d{5}(?:-\d{4})?)", line)
        if m:
            addr["city"]  = m.group(1).strip()[:40]
            addr["state"] = _fmt_state(m.group(2))
            addr["zip"]   = m.group(3).split("-")[0]
            break
        m2 = re.search(r"\b([A-Za-z]{2})\s+(\d{5})\b", line)
        if m2 and not addr["state"]:
            addr["state"] = _fmt_state(m2.group(1))
            addr["zip"]   = m2.group(2)
            prefix = line[:m2.start()].strip().rstrip(",").strip()
            if prefix:
                addr["city"] = prefix[:40]
            break
        if re.match(r"^(united states|us|usa)$", line.strip(), re.IGNORECASE):
            addr["country"] = "US"
            continue
        if not addr["address1"]:
            addr["address1"] = line[:60]
        elif not addr["address2"]:
            addr["address2"] = line[:60]

    if not addr["country"] and (addr["state"] or addr["zip"]):
        addr["country"] = "US"
    return addr


def _spatial_address(elements: List[dict], keywords: List[str],
                     skip: List[str] | None = None, max_rows: int = 10) -> dict:
    """Find keyword anchor element then collect text below it in the same column."""
    skip = skip or []
    skip_lower = [s.lower() for s in skip] + [
        "purch", "tmk#", "u/m", "pos ", "sub ", "ltn,", "ltl,",
        "fedex", "ascent", "routing", "payment terms", "freight terms",
    ]
    anchor = None
    for kw in keywords:
        for el in elements:
            if kw.lower() in el["text"].lower():
                anchor = el
                break
        if anchor:
            break
    if anchor is None:
        return {}

    ay, ax, ax1 = anchor["y"], anchor["x"], anchor["x1"]

    # FIX 3: restrict X range tightly to anchor column to avoid grabbing
    # left-column vendor/supplier block (e.g. Hatco CORP on TriMark POs)
    below = sorted(
        [e for e in elements
         if e["y"] > ay and e["y"] - ay <= 300
         and e["x"] >= ax - 40 and e["x"] <= ax1 + 150],
        key=lambda e: (e["y"], e["x"]),
    )

    lines: List[str] = []
    for el in below[:max_rows]:
        t = el["text"].strip()
        if not t:
            continue
        if any(s in t.lower() for s in skip_lower):
            break
        if re.match(r"^[=\-–]{3,}$", t):
            break
        lines.append(t)

    return _parse_addr_lines(lines)


def _regex_address(text: str, kind: str = "ship") -> dict:
    """Fallback address extraction using flat text regex."""
    addr = {"name":"","address1":"","address2":"","city":"","state":"","zip":"","country":""}
    kw   = (r"(?:Ship\s*To|Deliver\s*To|Delivery\s*Address|Ship-To)"
            if kind == "ship"
            else r"(?:Bill\s*To|Sold\s*To|Invoice\s*Address|Invoice\s*To)")
    stop = r"(?:Ship\s*To|Bill\s*To|Vendor|Supplier|Total|Items|Order|\Z)"
    m    = re.search(kw + r"\s*[:\-#\d]*\s*(.*?)" + stop,
                     text, re.IGNORECASE | re.DOTALL)
    if not m:
        return addr
    lines = [l.strip() for l in m.group(1).split("\n") if l.strip()]
    return _parse_addr_lines(lines)


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  5. LINE-ITEM EXTRACTION
# ╚══════════════════════════════════════════════════════════════════════════════
def _make_item(model: str, qty: int, unit_price: float,
               date: str, concept: str = "") -> dict:
    return {
        "item":             model[:30],
        "qty":              qty,
        "unitPrice":        round(unit_price, 2),
        "requestDate":      date,
        "priceDate":        date,
        "concept":          concept,
        "family":           "",          # not in PDFs — never computed from model
        "model":            model.upper() if model else "",
        "deliveryServices": "",
        "features":         "",
    }


def _extract_items(text: str, date: str, concept: str = "") -> List[dict]:
    items: List[dict] = []

    # Strategy A – TriMark page-2 pipe detail block:
    # "MODEL | ... | N EA | Unit Co st = $ X.XX | Extend ed Price = $ Y.YY"
    pat_a = re.compile(
        r"([A-Z][A-Z0-9\-]+)\s*\|.*?(\d+)\s*EA"
        r".*?Unit\s*Co\s*st\s*=\s*\$\s*([\d,\.]+)"
        r".*?Extend\s*ed\s*Price\s*=\s*\$\s*([\d,\.]+)",
        re.IGNORECASE | re.DOTALL,
    )
    for m in pat_a.finditer(text):
        items.append(_make_item(m.group(1), int(m.group(2)),
                                float(m.group(3).replace(",", "")), date, concept))
    if items:
        return _dedup_items(items)

    # Strategy B – numbered table: "1.  MODEL  ...  3  $290.50  $871.50"
    pat_b = re.compile(
        r"^\s*\d+\.\s+([A-Z][A-Z0-9\-]+)\s+.*?(\d+)\s+\$([\d,\.]+)\s+\$([\d,\.]+)\s*$",
        re.IGNORECASE | re.MULTILINE,
    )
    for m in pat_b.finditer(text):
        items.append(_make_item(m.group(1), int(m.group(2)),
                                float(m.group(3).replace(",", "")), date, concept))
    if items:
        return _dedup_items(items)

    # Strategy C – Singer arrow format: "-> (1) - MODEL - desc - $X EXT $Y"
    pat_c = re.compile(
        r"->\s*\((\d+)\)\s*-\s*([A-Z][A-Z0-9\-]+)\s*-"
        r".*?\$\s*([\d,\.]+)\s+EXT\s+\$?\s*([\d,\.]+)",
        re.IGNORECASE,
    )
    for m in pat_c.finditer(text):
        items.append(_make_item(m.group(2), int(m.group(1)),
                                float(m.group(3).replace(",", "")), date, concept))
    if items:
        return _dedup_items(items)

    # Strategy D – TriMark table row (page 1):
    # "MODEL-CODE  CUSTOMER  ITEM_NAME  QTY  EA  TMK#  PRICE  EA  DISCNT  DATE  LINE_NET"
    # FIX 8: removed ^ anchor, allow optional leading Pos number e.g. "1  GRAL-72D3 ..."
    pat_d = re.compile(
        r"(?:^|\n)\s*(?:\d+\s+)?([A-Z][A-Z0-9\-]{3,})\s+\S.+?\s+(\d+)\s+EA\s+\d+\s+"
        r"([\d,]+\.\d{2})\s+EA"
        r"(?:.*?(\d{1,2}[A-Za-z]{3}\d{4}|\d{2}/\d{2}/\d{4}))?",
        re.IGNORECASE | re.MULTILINE,
    )
    for m in pat_d.finditer(text):
        price = float(m.group(3).replace(",", ""))
        if price > 0:
            line_date = _fmt_date(m.group(4)) if m.group(4) else date
            items.append(_make_item(m.group(1), int(m.group(2)), price, line_date, concept))
    if items:
        return _dedup_items(items)

    # Strategy E – generic MODEL-CODE  N EA  price
    pat_e = re.compile(
        r"\b([A-Z]{2,10}[\-][A-Z0-9\-]+)\b(?:[^\n]*\n?){0,3}?[^\n]*?"
        r"\b(\d+)\s*EA(?:[^\n]*\n?){0,3}?[^\n]*?\$?\s*([\d,]+\.\d{2})\b",
        re.IGNORECASE,
    )
    for m in pat_e.finditer(text):
        price = float(m.group(3).replace(",", ""))
        if price > 0:
            items.append(_make_item(m.group(1), int(m.group(2)), price, date, concept))
    if items:
        return _dedup_items(items)

    # Strategy F – Bargreen format: "MODEL\nSUPPL_ITEM\nPRICE\nQTY\nEXT\nDESC"
    pat_f = re.compile(
        r"([A-Z0-9\-\+]{4,15})\s*\n+([\w\.]+)\s*\n+([\d,]+\.\d{2})\s*\n+"
        r"(l|i|o|\d+)\s*\n+([\d,]+\.\d{2})\s*\n+([^\n]+)",
        re.IGNORECASE,
    )
    for m in pat_f.finditer(text):
        price = float(m.group(3).replace(",", ""))
        qty_str = m.group(4).lower()
        qty = 1 if qty_str in ("l", "i", "o") else int(qty_str)
        if price > 0:
            items.append(_make_item(m.group(1), qty, price, date, concept))

    return _dedup_items(items)


def _dedup_items(items: List[dict]) -> List[dict]:
    seen: set[str] = set()
    out:  List[dict] = []
    for it in items:
        if it["model"] not in seen:
            seen.add(it["model"])
            out.append(it)
    return out


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  6. MAIN FIELD EXTRACTION
# ╚══════════════════════════════════════════════════════════════════════════════
_BAD_PO = {
    "box","no","number","page","date","form","blank",
    "print","info","copy","invoice","order","na",
}

# FIX 2 & 5: token set that must never appear as customerName or address name
_BAD_NAME_TOKENS = {
    "reprint", "copy", "draft", "void", "sample", "fax",
}


def extract_fields(pages: List[dict]) -> dict:
    """Given a list of Surya OCR page dicts, return all structured fields."""
    text, elements = _build_text_and_elements(pages)

    data: dict[str, Any] = {
        "customerName":        "",
        "po":                  "",
        "phoneNumber":         "",
        "buyerName":           "",
        "aka":                 "",
        "storeNumber":         "",
        "originationLocation": "",
        "enduserZip":          "",
        "workgroup":           "",
        "freightTerms":        "",
        "scheduleShipDate":    "",
        "desiredShipDate":     "",
        "marketSegment":       "",
        "overallPrice":        0.0,
        "oneTimeDiscount":     0.0,
        "items":               [],
        "shipToAddress":  {"name":"","address1":"","address2":"",
                           "city":"","state":"","zip":"","country":""},
        "billingAddress": {"name":"","address1":"","address2":"",
                           "city":"","state":"","zip":"","country":""},
    }

    # ── PO Number ─────────────────────────────────────────────────────────────
    po_patterns = [
        r"P/O\s*Number\s+([A-Za-z0-9\-_]+(?:\s+[A-Za-z0-9]{2,4})?)",
        r"(?:Purchase\s*Order\s*[Nn]o\.?|PO\s*[Nn]o\.?|CustPO|PO\s*#"
        r"|PO\s*Number|Purchase\s*Order\s*#|Purchase\s*Order\s*no\.?)"
        r"\s*[:\-]?\s*#?\s*([A-Za-z0-9\-_]{3,25})",
        r"Purchase\s*Order\s*no\.\s*:\s*([A-Za-z0-9\-_]{3,20})",
        r"(?:PO|P/O)\s+(?:#\s*)?([A-Za-z0-9\-_]{4,20})",
        r"\b(\d{6,10})\b",
    ]
    for pat in po_patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            raw = m.group(1).strip().replace(" ", "")
            if raw.lower() not in _BAD_PO and re.search(r"\d", raw):
                data["po"] = raw
                break

    # ── Customer Name ─────────────────────────────────────────────────────────
    cust = ""

    # a) Line after "PURCHASE ORDER" heading — filter table header tokens
    m = re.search(r"(?:PURCHASE ORDER\s*\n)([\w\s&\-\.,]+?)(?:\n|LLC|Inc\.?|Corp\.?)",
                  text, re.IGNORECASE)
    if m:
        cand = m.group(1).strip()
        bad_tokens = {"po", "po no", "pono", "supplier", "page", "date", "vendor",
                      "number", "order no", "delivery"}
        if (len(cand) > 3
                and "hatco" not in cand.lower()
                and cand.lower() not in bad_tokens
                and cand.lower() not in _BAD_NAME_TOKENS):
            cust = cand

    # b) All-caps company line (e.g. "SINGER EQUIPMENT COMPANY")
    if not cust:
        m = re.search(
            r"^([A-Z][A-Z\s&\-\.]+(?:EQUIPMENT|COMPANY|CORP|LLC|INC|SUPPLY|FOODSERVICE)[A-Z\s&\-\.]*)$",
            text, re.IGNORECASE | re.MULTILINE,
        )
        if m and "hatco" not in m.group(1).lower():
            cust = m.group(1).strip()

    # c) Sender display name from email header (org names only)
    if not cust:
        m = re.search(r'From:\s*"?([^"<\n]+?)"?\s*<[^>]+>', text, re.IGNORECASE)
        if m:
            sender = m.group(1).strip()
            if re.search(
                r"(group|equipment|fixture|supply|foodservice|advantage|"
                r"restaurant|trimark|bargreen|franke|mobile|singer|resco|blue ridge)",
                sender, re.IGNORECASE
            ):
                cust = sender

    # d) First meaningful ALL-CAPS line
    # FIX 2: expanded skip_tok to block watermarks, order numbers, address words
    if not cust:
        skip_tok = [
            "from:","sent:","to:","cc:","subject:","attachments:",
            "hatco","purchase order","disclaimer","please","thank",
            "general delivery","ship to","bill to","sold to",
            "united states","delivery","attention","attn",
            "reprint","copy","draft","void","sample","fax",
            "order no","order number","page ","p.o. box",
        ]
        for line in text.split("\n"):
            line = line.strip()
            if not (5 < len(line) <= 70):
                continue
            if "@" in line or "<" in line or re.search(r"https?://", line):
                continue
            if re.match(r"^\d", line):
                continue
            # FIX 2: skip order number and PO-number lines explicitly
            if re.match(r"^Order\s+No\.?\b", line, re.IGNORECASE):
                continue
            if re.match(r"^PO[-\s]?\d", line, re.IGNORECASE):
                continue
            if any(s in line.lower() for s in skip_tok):
                continue
            if re.match(r"^[A-Z][A-Z\s&\-\.]+$", line):
                cust = line
                break

    data["customerName"] = cust.strip()[:80]

    # ── Phone Number ──────────────────────────────────────────────────────────
    # Pattern: optional separator after area code handles (817)640-5415 format
    _PHONE_PAT = r"(\+?1?\s*\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]\d{4})"

    # Skip lines that are freight/logistics context — not PO contact phones
    _FREIGHT_SKIP = re.compile(
        r"(ascent|logistics|routing|freight|carrier|fedex|ups|truck|ltl|estes)",
        re.IGNORECASE,
    )

    # Step 1: phone near known contact labels — inline OR on next line
    phone_m = re.search(
        r"(?:Phone|Tel|Telephone|Confirm\s*to|Buyer\s*Phone|Contact)\s*[:\.]?\s*\n?\s*"
        + _PHONE_PAT,
        text, re.IGNORECASE,
    )
    if phone_m:
        # FIX: extend context 100 chars AFTER match so freight words on next line are caught
        line_ctx = text[max(0, phone_m.start() - 80):phone_m.end() + 100]
        if not _FREIGHT_SKIP.search(line_ctx):
            cleaned = _fmt_phone(phone_m.group(1))
            if len(cleaned) == 10:
                data["phoneNumber"] = cleaned

    # Step 2: phone in From: email header line
    if not data["phoneNumber"]:
        from_m = re.search(
            r"From:\s*[^\n]*?" + _PHONE_PAT,
            text, re.IGNORECASE,
        )
        if from_m:
            cleaned = _fmt_phone(from_m.group(1))
            if len(cleaned) == 10:
                data["phoneNumber"] = cleaned

    # Step 3: fallback — any phone in document NOT in a freight context line
    if not data["phoneNumber"]:
        for ph_m in re.finditer(_PHONE_PAT, text, re.IGNORECASE):
            line_start = text.rfind("\n", 0, ph_m.start()) + 1
            line_end   = text.find("\n", ph_m.end())
            full_line  = text[line_start: line_end if line_end != -1 else len(text)]
            if _FREIGHT_SKIP.search(full_line):
                continue
            cleaned = _fmt_phone(ph_m.group(1))
            if len(cleaned) == 10:
                data["phoneNumber"] = cleaned
                break

    # ── Dates ─────────────────────────────────────────────────────────────────
    # FIX 7: \n? allows value on NEXT line after header (TriMark "Delivery date" layout)
    m = re.search(
        r"(?:Desired\s*Ship\s*Date|Date\s*Required|Required\s*Date|Due\s*Date"
        r"|Delivery\s*[Dd]ate|To\s*arrive\s*on|Promised\s*Date"
        r"|Need\s*By\s*Date|Del\s*dt|Ship\s*Date)"
        r"[\s\:\-]*\n?\s*([\w\d\/\-]{5,12})",
        text, re.IGNORECASE,
    )
    if m:
        data["desiredShipDate"] = _fmt_date(m.group(1).strip())

    m = re.search(
        r"(?:PO[\s\-]*Date|Purchase\s*Order\s*date|PO\s*print\s*date|Date)"
        r"\s*[:\-]?\s*([\w\d\/\-]{5,12})",
        text, re.IGNORECASE,
    )
    if m:
        data["scheduleShipDate"] = _fmt_date(m.group(1).strip())

    if not data["scheduleShipDate"]:
        m = re.search(r"\b(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})\b", text)
        if m:
            data["scheduleShipDate"] = _fmt_date(m.group(1))

    # ── Overall Price ─────────────────────────────────────────────────────────
    total: float | None = None
    for line in text.split("\n"):
        if re.search(r"\b(total|order total|gross amount)\b", line, re.IGNORECASE):
            for a in re.findall(r"[\$]?\s*([\d,]{1,10}\.\d{2})", line):
                v = float(a.replace(",", ""))
                if total is None or v > total:
                    total = v

    if total is None:
        candidates = []
        for a in re.findall(r"\$\s*([\d,]+\.\d{2})", text) + \
                 re.findall(r"\b([\d]{1,5},\d{3}\.\d{2})\b", text):
            try:
                v = float(a.replace(",", ""))
                if 1 < v < 10_000_000:
                    candidates.append(v)
            except ValueError:
                pass
        if candidates:
            total = max(candidates)

    if total:
        data["overallPrice"] = total

    # ── Concept / AKA ─────────────────────────────────────────────────────────
    idx = text.lower().find("m/f:")
    if idx == -1:
        idx = text.lower().find("m/f -")
        if idx != -1:
            idx += 1

    if idx != -1:
        line_rest = text[idx + 4:].split("\n")[0].strip()
        # FIX 9: strip trailing dash / em-dash OCR artifacts
        line_rest = line_rest.strip("–-— ").strip("*").strip()
        if line_rest:
            data["aka"] = line_rest[:50]

    if not data["aka"]:
        # Support "Concept =" (TriMark) as well as ":" and "-"
        m = re.search(r"Concept\s*[:\-=]\s*([A-Za-z0-9\-\s\/\']+?)(?:\n|$)",
                      text, re.IGNORECASE)
        if m:
            # FIX 9: strip trailing dash artifacts
            data["aka"] = m.group(1).strip().rstrip("–-— ").strip()[:50]

    # ── Line Items ────────────────────────────────────────────────────────────
    items = _extract_items(text, data["scheduleShipDate"], data["aka"])
    if items:
        data["items"] = items

    # ── Addresses (spatial first, regex fallback) ─────────────────────────────
    if elements:
        ship = _spatial_address(
            elements,
            keywords=["Ship To:", "Ship to", "Ship-To:", "Delivery Address"],
            skip=["bill to", "terms", "buyer"],
        )
        if ship.get("name"):
            data["shipToAddress"] = ship

        bill = _spatial_address(
            elements,
            keywords=["Bill To:", "Bill to", "Sold To:", "Invoice Address"],
            skip=["ship to", "terms", "buyer"],
        )
        if bill.get("name"):
            data["billingAddress"] = bill

    if not data["shipToAddress"]["name"]:
        data["shipToAddress"] = _regex_address(text, "ship")
    if not data["billingAddress"]["name"]:
        data["billingAddress"] = _regex_address(text, "bill")

    # ── Buyer Name ────────────────────────────────────────────────────────────
    lines = [L.strip() for L in text.split("\n") if L.strip()]
    for i, line in enumerate(lines):
        if re.search(r"^(Buyer Name|Buyer)$", line, re.IGNORECASE):
            for cand in lines[i + 1:i + 10]:
                if cand.isupper() or len(cand) < 4:
                    continue
                if any(x in cand for x in ["Email","Terms","FOB","Ship","Col/Ppd","Date"]):
                    continue
                if re.match(r"\d{2}/\d{2}/\d{4}", cand):
                    continue
                if re.match(r"^[A-Z][A-Za-z\-]+\s+[A-Z][A-Za-z\-]+$", cand):
                    data["buyerName"] = cand
                    break
        if data["buyerName"]:
            break

        if re.search(r"^Buyer\b", line, re.IGNORECASE) and i > 0 and len(lines[i - 1]) > 5:
            cand = lines[i - 1]
            if re.match(r"^[A-Z][A-Za-z\-]+\s+[A-Z][A-Za-z\-]+$", cand):
                data["buyerName"] = cand
                break

    if not data["buyerName"]:
        m = re.search(
            r"(?:Authorized\s*Buyer\s*:|Purchasing\s*Agent"
            r"|Attention|Attn)\s*([A-Z][A-Za-z\s]+?)(?:\n|$|;|\|)",
            text, re.IGNORECASE,
        )
        if m:
            cand = m.group(1).strip()[:60]
            if len(cand) > 2 and not re.search(r"(name|email|ship|bill|terms)", cand, re.IGNORECASE):
                data["buyerName"] = cand

    # ── Freight Terms ─────────────────────────────────────────────────────────
    # FIX 6: reject long disclaimer sentences and header-label noise
    _BAD_FT = {"discrepancies", "reach out", "contact", "for delivery",
               "ship via", "po type", "buyer", "terms", "method"}

    # Step 1: value on next line after "Freight terms" header (TriMark table layout)
    m = re.search(r"Freight\s*terms?\s*\n\s*([A-Za-z0-9\/,\.]{2,25})(?:\n|$)",
                  text, re.IGNORECASE)
    if m:
        val = m.group(1).strip()
        if not any(b in val.lower() for b in _BAD_FT) and "\n" not in val:
            data["freightTerms"] = val

    # Step 2: inline label:value — cap at 25 chars
    if not data["freightTerms"]:
        m = re.search(
            r"(?:Freight\s*[Tt]erms?|FOB|Freight\s*Collect"
            r"|Delivery\s*[Tt]erms?)\s*[:\-]?\s*([A-Za-z0-9\s\/,\.]{2,25})(?:\n|$|\|)",
            text, re.IGNORECASE,
        )
        if m:
            val = m.group(1).strip()
            if not any(b in val.lower() for b in _BAD_FT) and len(val) <= 25:
                data["freightTerms"] = val

    # Step 3: keyword scan
    if not data["freightTerms"]:
        m = re.search(
            r"\b(Collect|Prepaid|FOB\s+\w+|Freight\s+Collect|PREPAID AND ADD)\b",
            text, re.IGNORECASE,
        )
        if m:
            data["freightTerms"] = m.group(1).strip()

    # ── Store Number ──────────────────────────────────────────────────────────
    m = re.search(
        r"(?:Store\s*[Nn]umber|Store\s*#|Unit\s*#|Loc\s*#|Location\s*#)\s*[:\-]?\s*([\w\d\-]+)",
        text, re.IGNORECASE,
    )
    if m:
        val = m.group(1).strip()
        if val.lower() not in {"s", "e", "n", "w"}:
            data["storeNumber"] = val

    # Extract from "BRAND_NAME #NNNN" pattern (e.g. "BONEFISH GRILL #0706")
    if not data["storeNumber"] and data["aka"]:
        m = re.search(
            rf"{re.escape(data['aka'])}\s*[#\-]\s*(\d{{3,6}})",
            text, re.IGNORECASE,
        )
        if m:
            data["storeNumber"] = m.group(1)

    # Extract from ship-to name field (FIX 3 side-effect — now correct address)
    if not data["storeNumber"]:
        ship_name = data["shipToAddress"].get("name", "")
        m = re.search(r"#(\d{3,6})", ship_name)
        if m:
            data["storeNumber"] = m.group(1)

    # Generic brand + location-type + store number
    if not data["storeNumber"]:
        m = re.search(
            r"(?:GRILL|RESTAURANT|PIZZA|CAFE|BURGER|KITCHEN)\s+#(\d{3,6})",
            text, re.IGNORECASE,
        )
        if m:
            data["storeNumber"] = m.group(1)

    # ── Workgroup ─────────────────────────────────────────────────────────────
    # Only set from OCR — never hardcoded
    m = re.search(r"Workgroup\s*[:\-]?\s*([A-Za-z0-9\s]+?)(?:\n|$)", text, re.IGNORECASE)
    if m:
        data["workgroup"] = m.group(1).strip()[:50]

    # ── Market Segment ────────────────────────────────────────────────────────
    m = re.search(r"MS:\s*([A-Za-z/\s]+?)(?:\n|$)", text, re.IGNORECASE)
    if m:
        data["marketSegment"] = m.group(1).strip()[:50]
    else:
        tl = text.lower()
        if any(k in tl for k in ("hospital", "clinic", "medical", "healthcare")):
            data["marketSegment"] = "Healthcare"
        elif any(k in tl for k in ("amusement", "arena", "museum")):
            data["marketSegment"] = "Amusement/Arena/Museum"
        elif any(k in tl for k in ("restaurant", "dining", "foodservice", "grill",
                                    "burger", "pizza", "cafe", "diner",
                                    "steakhouse", "kitchen", "olive garden",
                                    "applebee", "bonefish", "dunkin")):
            data["marketSegment"] = "Restaurant"
        # FIX 11: added "holmes", "community college" for Mobile Fixture PO
        elif any(k in tl for k in ("college", "university", "school",
                                    "holmes", "community college")):
            data["marketSegment"] = "Education"
        elif any(k in tl for k in ("convenience", "c-store")):
            data["marketSegment"] = "Convenience"
        else:
            data["marketSegment"] = ""

    # FIX 11: normalize non-standard values to canonical output strings
    _MS_NORMALIZE = {
        "college/university": "Education",
        "college":            "Education",
        "university":         "Education",
        "k-12":               "Education",
        "general foodservice": "",
    }
    if data["marketSegment"].lower() in _MS_NORMALIZE:
        data["marketSegment"] = _MS_NORMALIZE[data["marketSegment"].lower()]

    # ── Origination Location ──────────────────────────────────────────────────
    m = re.search(r"Origin\s*State\s*([A-Za-z]{2})", text, re.IGNORECASE)
    if m:
        data["originationLocation"] = m.group(1).upper()

    # FIX 10: fallback to billingAddress state when no explicit "Origin State" label
    if not data["originationLocation"] and data["billingAddress"].get("state"):
        data["originationLocation"] = data["billingAddress"]["state"]

    # ── Discount ──────────────────────────────────────────────────────────────
    m = re.search(
        r"(?:Discount|Discnt|One Time Discount|Less Discount)"
        r"\s*[:\-]?\s*[\$]?\s*([\d,]+\.\d{2})",
        text, re.IGNORECASE,
    )
    if m:
        try:
            val = float(m.group(1).replace(",", ""))
            if val > 0:
                data["oneTimeDiscount"] = val
        except Exception:
            pass

    # ── Derived: enduserZip ───────────────────────────────────────────────────
    if data["shipToAddress"].get("zip"):
        data["enduserZip"] = data["shipToAddress"]["zip"]

    # ── Fallbacks — OCR-derived only, no fake placeholders ───────────────────
    ship = data["shipToAddress"]
    if not ship["city"]:
        ship["city"] = ""
    if not ship["state"]:
        m = re.search(r"\b([A-Z]{2})\s+\d{5}\b", text)
        ship["state"] = _fmt_state(m.group(1)) if m else ""
    if not ship["zip"]:
        m = re.search(r"\b(\d{5})\b", text)
        ship["zip"] = m.group(1) if m else ""
    if not ship["country"]:
        ship["country"] = ""

    # FIX 5: clean bad billingAddress names (watermarks, order numbers)
    bill_name = data["billingAddress"].get("name", "")
    if (not bill_name
            or bill_name.lower() in _BAD_NAME_TOKENS
            or re.match(r"^Order\s+No\.?\b", bill_name, re.IGNORECASE)
            or re.match(r"^PO[-\s]?\d", bill_name, re.IGNORECASE)):
        data["billingAddress"]["name"] = data["customerName"]

    if not data["shipToAddress"]["name"]:
        data["shipToAddress"]["name"] = data["customerName"]

    if not data["po"]:
        data["po"] = ""

    # FIX 1: if customerName == aka (concept), it was wrongly captured — clear it
    # Example: Bonefish PO where "BONEFISH" was picked up as both customerName and aka
    if (data["customerName"]
            and data["aka"]
            and data["customerName"].upper() == data["aka"].upper()):
        data["customerName"] = ""

    if not data["customerName"]:
        data["customerName"] = ""

    # Apply concept to items
    for it in data["items"]:
        if not it["concept"] and data["aka"]:
            it["concept"] = data["aka"]

    return data


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  7. VALIDATION
# ╚══════════════════════════════════════════════════════════════════════════════
def validate(data: dict) -> List[str]:
    errors: List[str] = []
    if not data.get("po"):
        errors.append("PO number missing")
    if not data.get("customerName"):
        errors.append("Customer name missing")
    if not data.get("items"):
        errors.append("No line items found")
    if data.get("scheduleShipDate"):
        try:
            datetime.strptime(data["scheduleShipDate"], "%Y-%m-%d")
        except ValueError:
            errors.append("scheduleShipDate not YYYY-MM-DD")
    if not isinstance(data.get("overallPrice"), (int, float)) or data["overallPrice"] <= 0:
        errors.append("overallPrice is zero or invalid")
    ship = data.get("shipToAddress", {})
    if not all([ship.get("city"), ship.get("state"), ship.get("zip")]):
        errors.append("shipToAddress missing city/state/zip")
    return errors


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  8. BATCH PIPELINE
# ╚══════════════════════════════════════════════════════════════════════════════
_CSV_HEADERS = [
    "pdf_file", "po", "customerName", "overallPrice",
    "ship_city", "ship_state", "ship_zip",
    "items_count", "status", "errors",
]


def run_pipeline(input_folder: str, output_folder: str,
                 langs: List[str] | None = None) -> None:
    in_path  = Path(input_folder)
    out_path = Path(output_folder)
    out_path.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(in_path.glob("*.pdf"))
    if not pdfs:
        print(f"⚠  No PDF files found in: {in_path}")
        return

    print(f"Found {len(pdfs)} PDF(s) in '{in_path}'\n{'═' * 60}")

    engine = SuryaEngine(langs=langs)

    csv_path = out_path / "summary.csv"
    log_path = out_path / "error_log.txt"
    ok_n = fail_n = 0

    with open(csv_path, "w", newline="", encoding="utf-8") as csv_fh, \
         open(log_path, "w", encoding="utf-8")             as log_fh:

        writer = csv.writer(csv_fh)
        writer.writerow(_CSV_HEADERS)

        for pdf_path in pdfs:
            name = pdf_path.name
            print(f"\n── {name} {'─' * max(0, 55 - len(name))}")

            try:
                images = pdf_to_images(str(pdf_path))
                print(f"   Pages : {len(images)}")
            except Exception as exc:
                msg = f"PDF→image error: {exc}"
                _log_fail(writer, log_fh, name, msg)
                fail_n += 1
                continue

            try:
                pages = engine.ocr(images)
                total_lines = sum(len(p["text_lines"]) for p in pages)
                print(f"   Lines : {total_lines}")
            except Exception as exc:
                msg = f"OCR error: {exc}"
                _log_fail(writer, log_fh, name, msg)
                fail_n += 1
                continue

            try:
                record = extract_fields(pages)
            except Exception as exc:
                msg = f"Extraction error: {exc}"
                _log_fail(writer, log_fh, name, msg)
                fail_n += 1
                continue

            errs   = validate(record)
            status = "Success" if not errs else "Failed"

            safe_po   = re.sub(r"[^A-Za-z0-9_\-]", "_", record["po"]) or "NO_PO"
            json_name = f"{pdf_path.stem}_{safe_po}_extracted.json"
            json_out  = out_path / json_name
            try:
                with open(json_out, "w", encoding="utf-8") as jf:
                    json.dump(record, jf, indent=4, ensure_ascii=False)
            except Exception as exc:
                errs.append(f"JSON save error: {exc}")
                status = "Failed"

            ship      = record.get("shipToAddress", {})
            items_cnt = len(record.get("items", []))
            err_str   = "; ".join(errs)

            log_fh.write(f"{name} | {status}"
                         + (f" | {err_str}" if errs else "") + "\n")
            writer.writerow([
                name, record["po"], record["customerName"],
                record["overallPrice"],
                ship.get("city", ""), ship.get("state", ""), ship.get("zip", ""),
                items_cnt, status, err_str,
            ])

            icon = "✓" if status == "Success" else "✗"
            print(f"   {icon} PO={record['po']} | "
                  f"Customer={record['customerName']} | "
                  f"Total=${record['overallPrice']:,.2f} | "
                  f"Items={items_cnt} | {status}")
            for e in errs:
                print(f"     ↳ {e}")
            print(f"   → {json_name}")

            if status == "Success":
                ok_n += 1
            else:
                fail_n += 1

    print(f"\n{'═' * 60}")
    print(f"Complete.  ✓ Success: {ok_n}   ✗ Failed: {fail_n}")
    print(f"JSON files : {out_path}")
    print(f"CSV summary: {csv_path}")
    print(f"Error log  : {log_path}")


def _log_fail(writer, log_fh, name: str, msg: str) -> None:
    print(f"   ✗ {msg}")
    log_fh.write(f"{name} | FAILED | {msg}\n")
    writer.writerow([name, "", "", "", "", "", "", 0, "Failed", msg])


# ╔══════════════════════════════════════════════════════════════════════════════
# ║  9. CLI ENTRY-POINT
# ╚══════════════════════════════════════════════════════════════════════════════
def _cli() -> argparse.Namespace:
    here = Path(__file__).parent
    p = argparse.ArgumentParser(
        description="Batch Surya-OCR PDF data extractor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--input",  "-i", default=str(here / "input_pdfs"),
                   help="Folder of PDF files  (default: ./input_pdfs)")
    p.add_argument("--output", "-o", default=str(here / "extracted_json"),
                   help="Output folder         (default: ./extracted_json)")
    p.add_argument("--langs",  "-l", default="en",
                   help="Comma-separated OCR language codes  (default: en)")
    return p.parse_args()


if __name__ == "__main__":
    args  = _cli()
    langs = [l.strip() for l in args.langs.split(",")]
    run_pipeline(
        input_folder  = args.input,
        output_folder = args.output,
        langs         = langs,
    )