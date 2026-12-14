"""Source spans, compiler errors and non-fatal diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Span:
    """A region of source text. Lines and columns are 1-based; ``end_column`` is exclusive."""

    line: int
    column: int
    end_line: int
    end_column: int

    @classmethod
    def from_token(cls, token) -> "Span":
        return cls(token.line, token.column, token.end_line, token.end_column)

    @classmethod
    def from_meta(cls, meta) -> "Span":
        return cls(meta.line, meta.column, meta.end_line, meta.end_column)

    def __str__(self) -> str:
        return f"{self.line}:{self.column}"


def excerpt(source: str, span: Span) -> str:
    """The source line of ``span`` with a caret underline."""
    lines = source.splitlines()
    if not 1 <= span.line <= len(lines):
        return ""
    text = lines[span.line - 1]
    if span.end_line == span.line:
        width = span.end_column - span.column
    else:
        width = len(text) - span.column + 1
    return f"    {text}\n    {' ' * (span.column - 1)}{'^' * max(width, 1)}"


class QccError(Exception):
    """Base class for every error the compiler reports about a source program."""

    kind = "error"

    def __init__(self, message: str, span: Optional[Span] = None, hint: Optional[str] = None):
        super().__init__(message)
        self.message = message
        self.span = span
        self.hint = hint

    def format(self, source: Optional[str] = None, filename: str = "<source>") -> str:
        location = f"{filename}:{self.span}" if self.span else filename
        out = f"{location}: {self.kind}: {self.message}"
        if source is not None and self.span is not None:
            shown = excerpt(source, self.span)
            if shown:
                out += "\n" + shown
        if self.hint:
            out += f"\n    hint: {self.hint}"
        return out


class ParseError(QccError):
    kind = "syntax error"


class TypeCheckError(QccError):
    kind = "type error"


class ResourceLimitError(QccError):
    kind = "resource limit"


@dataclass(frozen=True)
class Diagnostic:
    """A non-fatal message: ``severity`` is "note" or "warning"."""

    severity: str
    message: str
    span: Optional[Span] = None

    def format(self, source: Optional[str] = None, filename: str = "<source>") -> str:
        location = f"{filename}:{self.span}" if self.span else filename
        out = f"{location}: {self.severity}: {self.message}"
        if source is not None and self.span is not None:
            shown = excerpt(source, self.span)
            if shown:
                out += "\n" + shown
        return out
