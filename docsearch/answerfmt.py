"""Conservative formatting of answers against retrieved evidence."""
import re


_NUMBER = r"\d+(?:\.\d+)?"
_UNIT = re.compile(rf"(?<![\w.])({_NUMBER})[ \t]*(v|hz|m3|m³)(?![\w])", re.IGNORECASE)
_RATING = re.compile(rf"(?<![A-Za-z0-9_.])({_NUMBER})[ \t]*V(?:[ \t]*[、，,][ \t]*|[ \t]+)({_NUMBER})[ \t]*Hz(?![\w])", re.IGNORECASE)
_ROW = re.compile(rf"電源\s*(?:=\s*)?([13]|單相|三相)[ \t]+({_NUMBER})[ \t]*V[ \t]+({_NUMBER})[ \t]*Hz(?![\w])", re.IGNORECASE)
_PHASE_MARK = re.compile(rf"(?<![\w.])([13])[ \t]*[Øøφψ][ \t]*(?={_NUMBER}[ \t]*V(?![\w]))")
_STRAY = re.compile(r"(?<![\w.])([13])[ \t]+$")
_PHASE = re.compile(r"單相|单相|三相|single[ -]?phase|three[ -]?phase|\b[13][ -]?phase\b", re.IGNORECASE)
_UNIT_TEXT = r"[A-Za-zμ%℃°³²][A-Za-zμ%℃°³²/]*"
_VOLT = re.compile(rf"(?<![\w.])({_NUMBER})[ \t]*V(?![\w])")
_SIZE = re.compile(rf"(?<![\w.])(?:\(\d+\))?L({_NUMBER})[ \t]*[×xX][ \t]*W({_NUMBER})[ \t]*[×xX][ \t]*H({_NUMBER})[ \t]*/[ \t]*D({_NUMBER})(?!\w|\.\d)")
_QTY = re.compile(rf"(?<![\w.])({_NUMBER})[ \t]*({_UNIT_TEXT})(?!\w)")
_BOUND = re.compile(rf"([<>≦≤≧≥])[ \t]*({_NUMBER})(?!\d|\.\d)(?:[ \t]*({_UNIT_TEXT})(?!\w))?")
_COMPARATOR = re.compile(r"小於|大於|超過|低於|高於|以下|以上|[<>≦≧≤≥]")
_LIMIT_WORD = {"<": "小於", "≦": "不大於", "≤": "不大於", ">": "大於", "≧": "不小於", "≥": "不小於"}
_CHUNK_LINE = re.compile(
    r"\s*(?:(?:使用之?|相關)\s*)?chunk\s+ids?(?:\s+used)?\s*[:：]\s*"
    r"[\s,，、;；\[\]()（）]*(?:[A-Za-z0-9_.-]+#\d+|\[F\d+\])"
    r"(?:[\s,，、;；\[\]()（）]+(?:[A-Za-z0-9_.-]+#\d+|\[F\d+\]))*"
    r"[\s,，、;；\[\]()（）]*", re.IGNORECASE)


def strip_chunk_id_lines(answer: str) -> str:
    """Remove standalone chunk-ID lists for display, preserving inline citations."""
    lines = answer.splitlines(keepends=True)
    kept = [line for line in lines if not _CHUNK_LINE.fullmatch(line)]
    return ''.join(kept).rstrip('\r\n') if len(kept) != len(lines) else answer



def normalize(answer: str, question: str, contexts: list[str]) -> str:
    """Format units, add evidence-backed phase, decode tank sizes and limit comparators."""
    units = {"v": "V", "hz": "Hz", "m3": "m3", "m³": "m³"}
    formatted = _UNIT.sub(lambda m: m.group(1) + (" " if m.group(2).lower().startswith("m") else "") + units[m.group(2).lower()], answer)
    formatted = _PHASE_MARK.sub(lambda m: ("單相" if m.group(1) == "1" else "三相") + " ", formatted)
    if not _PHASE.search(formatted):
        if any(word in question for word in ("電源", "電壓", "相")):
            formatted = _rating_phase(formatted, contexts)
        if any(word in question for word in ("電源", "電壓")):
            formatted = _voltage_phase(formatted, contexts)
    if "尺寸" in question:
        formatted = _size(formatted)
    if "上限" in question or "下限" in question:
        formatted = _limit(formatted, contexts)
    return formatted


def _rating_phase(formatted: str, contexts: list[str]) -> str:
    ratings = list(_RATING.finditer(formatted))
    if not ratings or len({m.groups() for m in ratings}) != 1:
        return formatted
    rating = ratings[0]
    phases = {row.group(1).replace("單相", "1").replace("三相", "3") for text in contexts for row in _ROW.finditer(text)
              if row.group(2) == rating.group(1) and row.group(3) == rating.group(2)}
    if len(phases) != 1:
        return formatted
    phase = phases.pop()
    name = "單相" if phase == "1" else "三相"
    out = formatted
    for rating in reversed(ratings):
        head = _head(out, rating.start(), phase)
        if head is None:
            return formatted
        out = head + name + " " + out[rating.start():]
    return out


def _head(formatted: str, start: int, phase: str) -> str | None:
    """Text before a voltage at `start`, minus a lone 1/3 digit that matches `phase`; None when that digit contradicts it."""
    head = formatted[:start]
    stray = _STRAY.search(head)
    if stray is None:
        return head
    return head[:stray.start()] if stray.group(1) == phase else None


def _voltage_phase(formatted: str, contexts: list[str]) -> str:
    volts = list(_VOLT.finditer(formatted))
    if len(volts) != 1 or "hz" in formatted.lower():
        return formatted
    volt = volts[0]
    rows = {(row.group(1).replace("單相", "1").replace("三相", "3"), row.group(3))
            for text in contexts for row in _ROW.finditer(text) if row.group(2) == volt.group(1)}
    if len(rows) != 1:
        return formatted
    phase, hz = rows.pop()
    head = _head(formatted, volt.start(), phase)
    if head is None:
        return formatted
    name = "單相" if phase == "1" else "三相"
    return head + f"{name} {volt.group(1)}V {hz}Hz" + formatted[volt.end():]


def _size(formatted: str) -> str:
    if all(word in formatted for word in ("長", "寬", "有效水深")):
        return formatted
    return _SIZE.sub(lambda m: f"{m.group(0)}（長 {m.group(1)} cm、寬 {m.group(2)} cm、池高 {m.group(3)} cm、有效水深 {m.group(4)} cm）", formatted)


def _limit(formatted: str, contexts: list[str]) -> str:
    quantities = list(_QTY.finditer(formatted))
    if len(quantities) != 1 or _COMPARATOR.search(formatted):
        return formatted
    qty = quantities[0]
    bounds = [m for text in contexts for m in _BOUND.finditer(text) if m.group(2) == qty.group(1)]
    same = {m.group(1) for m in bounds if m.group(3) == qty.group(2)}
    if len(same) != 1 or {m.group(1) for m in bounds} != same:
        return formatted
    return formatted[:qty.start()] + _LIMIT_WORD[same.pop()] + " " + formatted[qty.start():]
