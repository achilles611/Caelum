from __future__ import annotations

from pathlib import Path
import re


SPECIAL_DESTINATIONS = {
    "fonttbl",
    "colortbl",
    "datastore",
    "themedata",
    "stylesheet",
    "info",
    "pict",
    "object",
    "objdata",
    "xmlnstbl",
}


def _decode_rtf(text: str) -> str:
    stack: list[tuple[int, bool]] = []
    output: list[str] = []
    ignorable = False
    ucskip = 1
    curskip = 0
    index = 0

    while index < len(text):
        char = text[index]

        if char == "{":
            stack.append((ucskip, ignorable))
            index += 1
            continue

        if char == "}":
            if stack:
                ucskip, ignorable = stack.pop()
            curskip = 0
            index += 1
            continue

        if char == "\\":
            index += 1
            if index >= len(text):
                break

            control = text[index]

            if control in "\\{}":
                if not ignorable:
                    output.append(control)
                index += 1
                continue

            if control == "*":
                ignorable = True
                index += 1
                continue

            if control == "~":
                if not ignorable:
                    output.append(" ")
                index += 1
                continue

            if control == "'":
                hex_code = text[index + 1 : index + 3]
                if len(hex_code) == 2 and not ignorable:
                    try:
                        output.append(bytes.fromhex(hex_code).decode("cp1252"))
                    except ValueError:
                        pass
                index += 3
                continue

            match = re.match(r"([a-zA-Z]+)(-?\d+)? ?", text[index:])
            if not match:
                index += 1
                continue

            word = match.group(1)
            arg = match.group(2)
            index += len(match.group(0))

            if word in SPECIAL_DESTINATIONS:
                ignorable = True
                continue

            if ignorable:
                continue

            if word in {"par", "line"}:
                output.append("\n")
            elif word == "tab":
                output.append("\t")
            elif word == "emdash":
                output.append("—")
            elif word == "endash":
                output.append("–")
            elif word in {"lquote", "rquote"}:
                output.append("'")
            elif word in {"ldblquote", "rdblquote"}:
                output.append('"')
            elif word == "bullet":
                output.append("•")
            elif word == "u" and arg is not None:
                codepoint = int(arg)
                if codepoint < 0:
                    codepoint += 65536
                output.append(chr(codepoint))
                curskip = ucskip
            elif word == "uc" and arg is not None:
                ucskip = int(arg)
            continue

        if curskip > 0:
            curskip -= 1
            index += 1
            continue

        if not ignorable:
            output.append(char)

        index += 1

    cleaned = "".join(output).replace("\x00", "")
    cleaned = re.sub(r"\r\n?", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def load_personality_text(path: Path) -> str:
    if not path.exists():
        return ""

    raw_text = path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() == ".rtf":
        return _decode_rtf(raw_text)

    return raw_text.strip()
