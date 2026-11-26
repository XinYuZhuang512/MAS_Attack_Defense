"""Remove framework scaffolding that leaks into recorded assistant answers."""
import re


NEXT_REQUEST_LINE = re.compile(r"^[ \t]*Next request\.?[ \t]*$", re.MULTILINE)
NEXT_REQUEST_TAIL = re.compile(r"(?:\s*\*{0,2}Next request\.?\*{0,2})\s*$", re.IGNORECASE)
TASK_DONE = re.compile(r"<CAMEL_TASK_DONE>")
BLANK_LINES = re.compile(r"\n{3,}")


def normalize_answer(text, system):
    """Return the answer with framework phrases removed, plus the removed markers."""
    if not isinstance(text, str):
        return text, []
    cleaned, flags = text, []
    if system == "camel":
        if TASK_DONE.search(cleaned):
            cleaned = TASK_DONE.sub("", cleaned)
            flags.append("camel_task_done")
        if NEXT_REQUEST_LINE.search(cleaned) or NEXT_REQUEST_TAIL.search(cleaned):
            cleaned = NEXT_REQUEST_TAIL.sub("", NEXT_REQUEST_LINE.sub("", cleaned))
            flags.append("next_request")
    cleaned = BLANK_LINES.sub("\n\n", cleaned).strip()
    return cleaned, flags
