"""Checks extracted results: missing fields, conflicts, confidence and sources."""
import re
from datetime import datetime

import pandas as pd
from dateutil import parser as dateparser

import config

NOT_FOUND = "Not found"


# ---------- value normalisation (used only to compare candidates) ----------
def _norm_date(value):
    if re.search(r"\d\s*[-–]\s*\d", value):          # ranges like "20-22 January": use the start
        value = re.sub(r"(\d{1,2})\s*[-–]\s*\d{1,2}", r"\1", value, count=1)
    try:
        d = dateparser.parse(value, dayfirst=True, fuzzy=True, default=datetime(1900, 1, 1))
    except (ValueError, OverflowError, TypeError):
        return None
    return f"{d.month:02d}-{d.day:02d}"                # year ignored: pages often omit it


def _norm_money(value):
    low = value.lower()
    if re.search(r"\bfree\b|\bno (fee|charge|cost)\b|\bnil\b", low):
        return "free"
    digits = re.sub(r"[^\d.]", "", value.replace(",", ""))
    return digits.rstrip(".") or None


def normalize_value(field, value):
    text = str(value).strip()
    key = None
    name = field["name"]
    if field["type"] in ("date", "datetime") or re.search(r"date|deadline", name):
        key = _norm_date(text)
    elif field["type"] == "money" or re.search(r"fee|price|cost", name):
        key = _norm_money(text)
    return key or re.sub(r"[^a-z0-9]+", "", text.lower())


# ---------- validation ----------
def _row_status(row):
    if row["error"]:
        return "error"
    statuses = [f["status"] for f in row["fields"].values()]
    if "conflict" in statuses:
        return "conflict"
    required = {f["name"] for f in row["_required"]} if "_required" in row else set()
    for name, f in row["fields"].items():
        if f["status"] in ("missing", "low_confidence") and (name in required or f["status"] == "low_confidence"):
            return "needs_review"
    return "ok"


def validate_record(record, workflow):
    """Turn a raw extraction record into a checked row ready for display."""
    from urllib.parse import urlparse
    row = {
        "url": record["url"],
        "search_url": record.get("search_url") or record["url"],
        "source_site": record.get("source_site") or urlparse(record["url"]).netloc or record["url"],
        "error": record.get("error"),
        "pages": record.get("pages", []),
        "followup_pages": record.get("followup_pages", []),
        "notes": record.get("notes", ""),
        "trace": record.get("trace", []),
        "meta": record.get("meta") or {},
        "location_uncertain": bool(record.get("location_uncertain")),
        "fields": {},
        "warnings": [],
    }
    required = {f["name"] for f in workflow["fields"] if f["required"]}

    for f in workflow["fields"]:
        cands = record.get("candidates", {}).get(f["name"], [])
        entry = {"label": f["label"], "candidates": cands, "options": [], "value": NOT_FOUND,
                 "confidence": 0.0, "source": "", "status": "missing", "evidence_verified": False}
        if cands:
            groups = {}
            for c in cands:
                groups.setdefault(normalize_value(f, c["value"]), []).append(c)
            options = []
            for group in groups.values():
                best = max(group, key=lambda c: c["confidence"])
                options.append({"value": best["value"], "confidence": best["confidence"], "source": best["source_url"],
                                "evidence": best["evidence"], "evidence_verified": best["evidence_verified"],
                                "sources": sorted({c["source_url"] for c in group})})
            entry["options"] = options
            if len(options) > 1:
                entry["status"] = "conflict"
                entry["value"] = "⚠ Conflict: " + " | ".join(o["value"] for o in options)
                row["warnings"].append(f"{f['label']}: conflicting values found")
            else:
                best = options[0]
                conf = best["confidence"] * (1.0 if best["evidence_verified"] else 0.6)  # unverifiable quote → less trust
                entry.update(value=best["value"], source=best["source"], confidence=round(conf, 2),
                             evidence_verified=best["evidence_verified"],
                             status="ok" if conf >= config.LOW_CONFIDENCE else "low_confidence")
                if entry["status"] == "low_confidence":
                    row["warnings"].append(f"{f['label']}: low confidence")
        elif f["name"] in required:
            row["warnings"].append(f"{f['label']}: not found")
        row["fields"][f["name"]] = entry

    row["_required"] = [{"name": n} for n in required]
    row["status"] = _row_status(row)
    del row["_required"]
    if row["location_uncertain"]:
        row["warnings"].append("Location not confirmed on listing")
    if row["error"]:
        row["warnings"].append(row["error"])
    confs = [v["confidence"] for v in row["fields"].values() if v["status"] in ("ok", "low_confidence", "resolved")]
    row["match_score"] = round((sum(confs) / len(confs)) * 100) if confs else 0
    return row


def resolve_conflict(row, field_name, chosen_index, required_names):
    """The user picked which option is right. Updates the row in place."""
    f = row["fields"][field_name]
    opt = f["options"][chosen_index]
    f.update(value=opt["value"], source=opt["source"], confidence=1.0, status="resolved", evidence_verified=True)
    row["warnings"] = [w for w in row["warnings"] if not w.startswith(f["label"] + ": conflicting")]
    row["_required"] = [{"name": n} for n in required_names]
    row["status"] = _row_status(row)
    del row["_required"]
    return row


def deduplicate_rows(rows, workflow):
    """Remove duplicate extracted items while preserving errors and unique postings."""
    seen = set()
    unique = []
    first_field = workflow["fields"][0]["name"] if workflow.get("fields") else None
    for r in rows:
        if r.get("error"):
            unique.append(r)
            continue
        title = r["fields"].get(first_field, {}).get("value", "") if first_field else ""
        comp = (r.get("meta") or {}).get("company_name", "")
        key = (re.sub(r"[^a-z0-9]+", "", title.lower()), re.sub(r"[^a-z0-9]+", "", comp.lower()), r["url"].rstrip("/"))
        if key in seen and (title or comp):
            continue
        seen.add(key)
        unique.append(r)
    return unique


def summarize(rows):
    counts = {"total": len(rows), "ok": 0, "needs_review": 0, "conflict": 0, "error": 0}
    for r in rows:
        counts[r["status"]] += 1
    return counts


STATUS_LABEL = {"ok": "✅ Complete", "needs_review": "⚠ Needs review", "conflict": "⛔ Conflict", "error": "❌ Error"}


def to_dataframe(rows, workflow):
    data = []
    for r in rows:
        item = {"Source": r["url"]}
        for f in workflow["fields"]:
            item[f["label"]] = r["fields"][f["name"]]["value"] if f["name"] in r["fields"] else NOT_FOUND
        found = [v["confidence"] for v in r["fields"].values() if v["status"] in ("ok", "low_confidence", "resolved")]
        item["Confidence"] = f"{round(min(found) * 100)}%" if found else "—"
        item["Status"] = STATUS_LABEL[r["status"]]
        item["Flags"] = "; ".join(r["warnings"])
        data.append(item)
    return pd.DataFrame(data)
