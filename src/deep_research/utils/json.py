"""Model-independent JSON extraction (legacy error wording retained)."""

import json
import re
from typing import Any


def _remove_property_openers(text):
    """Remove only spurious '{' where the parser expects an object property.

    Observed factor_status output uses , {"f02": ... inside an existing object.
    No values/keys/commas/closing delimiters may change; full parsing is required.
    """
    fixed = text
    for _ in range(64):
        try:
            value = json.loads(fixed)
            return value if fixed != text and isinstance(value, dict) else None
        except json.JSONDecodeError as error:
            if (
                error.msg != "Expecting property name enclosed in double quotes"
                or fixed[error.pos : error.pos + 1] != "{"
            ):
                return None
            tail = fixed[error.pos + 1 :].lstrip()
            try:
                key, end = json.JSONDecoder().raw_decode(tail)
            except json.JSONDecodeError:
                return None
            if not isinstance(key, str) or not tail[end:].lstrip().startswith(":"):
                return None
            fixed = fixed[: error.pos] + fixed[error.pos + 1 :]
    return None


def _close_final_array(text, error):
    """Insert one missing array closer before the final root brace only."""
    if error.pos != len(text) - 1 or not text.endswith("}"):
        return None
    stack, quoted, escaped = [], False, False
    for char in text[:-1]:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]":
            if not stack or (stack.pop(), char) not in (("{", "}"), ("[", "]")):
                return None
    if quoted or stack != ["{", "["]:
        return None
    fixed = text[:-1] + "]}"
    try:
        value = json.loads(fixed)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _complete_containers(text):
    """Only close a bounded, otherwise complete nested JSON value at EOF."""
    text = text.rstrip()
    if not text.startswith("{") or not text.endswith(("}", "]")):
        return None
    stack, quoted, escaped = [], False, False
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]":
            if not stack or (stack.pop(), char) not in (("{", "}"), ("[", "]")):
                return None
    if quoted or not 0 < len(stack) <= 3:
        return None
    return text + "".join("}" if char == "{" else "]" for char in reversed(stack))


def extract_json(raw: str, *, observer=None) -> dict[str, Any]:
    text = raw.strip()
    candidates = [text]
    fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates.extend(fenced)
    # Never fall through a malformed outer object into a valid nested object.
    # That silently turns e.g. world_change into the entire graph response.
    start = text.find("{")
    if start >= 0 and not text.startswith(("{", "[")):
        candidates.append(text[start:])
    for candidate in candidates:
        candidate = candidate.strip()
        try:
            value, end = json.JSONDecoder().raw_decode(candidate)
            tail = candidate[end:].strip()
            if tail and any(char in tail for char in "{}[]"):
                # Multiple objects / surplus delimiters need their dedicated
                # validation path, never silent acceptance of the first object.
                raise json.JSONDecodeError("Unexpected JSON content after root", candidate, end)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError as exc:
            repaired = _remove_property_openers(candidate)
            if repaired is not None:
                if observer:
                    observer.emit(
                        "json.property_opener_repaired",
                        "Removed surplus openers at object-property positions; keys and values unchanged",
                    )
                return repaired
            # Observed complete state list ends with one extra object closer:
            # ..."weight":0.1}}]}. Remove only that final surplus delimiter,
            # and only accept if the entire unchanged remainder parses.
            if re.fullmatch(r"}\s*]\s*}\s*", candidate[exc.pos :]):
                try:
                    value = json.loads(candidate[: exc.pos] + candidate[exc.pos + 1 :])
                except json.JSONDecodeError:
                    value = None
                if isinstance(value, dict):
                    if observer:
                        observer.emit(
                            "json.final_surplus_brace_repaired",
                            "Removed one surplus object closer before the final array/root closers; values unchanged",
                        )
                    return value
            repaired = _close_final_array(candidate, exc)
            if repaired is not None:
                if observer:
                    observer.emit(
                        "json.final_array_repaired",
                        "Inserted missing array closer before final root brace; values unchanged",
                    )
                return repaired
            if exc.pos < len(candidate) - 1:
                continue
            completed = _complete_containers(candidate)
            if completed is not None:
                try:
                    value = json.loads(completed)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict):
                    if observer:
                        observer.emit(
                            "json.container_closure_repaired",
                            "Closed missing JSON containers at EOF; values unchanged",
                            appended=completed[len(candidate) :],
                        )
                    return value
    raise ValueError("Pi response did not contain a JSON object")
