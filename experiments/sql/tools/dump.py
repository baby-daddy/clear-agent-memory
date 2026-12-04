from __future__ import annotations

import re
from typing import Iterator


def split_statements(text: str) -> Iterator[str]:
    chunk: list[str] = []
    quote: str | None = None
    escaped = False
    for char in text:
        chunk.append(char)
        if escaped:
            escaped = False
            continue
        if char == "\\" and quote in {"'", '"'}:
            escaped = True
            continue
        if quote is None and char in {"'", '"', "`"}:
            quote = char
            continue
        if quote is not None and char == quote:
            quote = None
            continue
        if char == ";" and quote is None:
            statement = "".join(chunk[:-1]).strip()
            if statement:
                yield statement
            chunk = []
    trailing = "".join(chunk).strip()
    if trailing:
        yield trailing


def normalize_mysql_escapes(statement: str) -> str:
    result: list[str] = []
    quote: str | None = None
    index = 0
    while index < len(statement):
        char = statement[index]
        if quote is None:
            result.append(char)
            if char in {"'", '"', "`"}:
                quote = char
            index += 1
            continue
        if char == "\\" and quote in {"'", '"'} and index + 1 < len(statement):
            nxt = statement[index + 1]
            decoded = {"n": "\n", "r": "\r", "t": "\t", "0": "\x00"}.get(nxt, nxt)
            if nxt == quote:
                result.append(quote * 2)
            else:
                result.append(decoded)
            index += 2
            continue
        result.append(char)
        if char == quote:
            quote = None
        index += 1
    return "".join(result)


def normalize_create(statement: str) -> str:
    statement = re.sub(r"(?is)\)\s*ENGINE\s*=.*$", ")", statement)
    statement = re.sub(r"(?i)\s+AUTO_INCREMENT\b", "", statement)
    statement = re.sub(r"(?i)\bdouble\b", "REAL", statement)
    statement = re.sub(r"(?i)\bint\b", "INTEGER", statement)
    statement = re.sub(r"(?i)\s+UNSIGNED\b", "", statement)
    statement = re.sub(r"(?i)\s+CHARACTER\s+SET\s+\w+", "", statement)
    statement = re.sub(r"(?i)\s+COLLATE\s+\w+", "", statement)
    return statement
