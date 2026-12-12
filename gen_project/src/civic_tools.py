"""Deterministic fee and processing-date tools for the tool agent."""

import calendar
import re
from datetime import datetime, timedelta
from typing import Any, Dict, Optional


FEE_CATALOG = {
    "passport_36_5_normal": (4500, "CSG-07"),
    "passport_36_5_urgent": (7500, "CSG-07"),
    "passport_36_5_fast_track": (12500, "CSG-07"),
    "passport_36_10_normal": (6700, "CSG-07"),
    "passport_36_10_urgent": (11200, "CSG-07"),
    "passport_36_10_fast_track": (16200, "CSG-07"),
    "learner_permit_category": (500, "CSG-11"),
}


def calculate_fee(service_key: str, quantity: int = 1) -> Dict[str, Any]:
    if service_key not in FEE_CATALOG:
        return {"ok": False, "error": "Fee is not available in the verified corpus."}
    unit_fee, source = FEE_CATALOG[service_key]
    quantity = max(1, int(quantity))
    return {"ok": True, "service_key": service_key, "unit_fee_pkr": unit_fee,
            "quantity": quantity, "total_fee_pkr": unit_fee * quantity,
            "source_doc_id": source}


def calculate_processing_date(start_date: str, days: int,
                              working_days: bool = True) -> Dict[str, Any]:
    start = datetime.strptime(start_date, "%Y-%m-%d").date()
    current, added = start, 0
    while added < max(0, int(days)):
        current += timedelta(days=1)
        if not working_days or current.weekday() < 5:
            added += 1
    return {"ok": True, "start_date": start.isoformat(), "days": int(days),
            "day_type": "working days" if working_days else "calendar days",
            "estimated_date": current.isoformat(),
            "estimated_date_display": f"{calendar.day_name[current.weekday()]}, {current.strftime('%d %B %Y')}",
            "note": "Public holidays are not included in this estimate."}


def _parse_date(query: str) -> Optional[str]:
    iso = re.search(r"\b20\d{2}-\d{2}-\d{2}\b", query)
    if iso:
        return iso.group(0)
    named = re.search(
        r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+20\d{2}\b",
        query, re.IGNORECASE,
    )
    return datetime.strptime(named.group(0), "%d %B %Y").date().isoformat() if named else None


def infer_and_run_tools(query: str) -> Dict[str, Any]:
    q, results = query.lower(), {}
    if "passport" in q and any(k in q for k in ["fee", "cost", "total", "pay"]):
        validity = "10" if "10 year" in q or "ten year" in q else "5"
        speed = "fast_track" if "fast track" in q else "urgent" if "urgent" in q else "normal"
        results["fee_calculator"] = calculate_fee(f"passport_36_{validity}_{speed}")
    elif "learner" in q and any(k in q for k in ["fee", "cost", "total", "pay"]):
        match = re.search(r"\b(\d+)\s+(?:vehicle\s+)?categories?\b", q)
        quantity = int(match.group(1)) if match else 1
        if any(k in q for k in ["motorcycle and car", "car and motorcycle", "bike and car"]):
            quantity = 2
        results["fee_calculator"] = calculate_fee("learner_permit_category", quantity)
    parsed_date = _parse_date(query)
    days = re.search(r"\b(\d+)\s+(working\s+|calendar\s+)?days?\b", q)
    if parsed_date and days and any(k in q for k in ["ready", "date", "complete", "receive", "processing"]):
        results["processing_date_calculator"] = calculate_processing_date(
            parsed_date, int(days.group(1)), working_days=days.group(2) != "calendar "
        )
    return results
