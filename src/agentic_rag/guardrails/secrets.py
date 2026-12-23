
"""Secret detection for generated answers and retrieved content.

Detection layers:
1. Known vendor token formats.
2. Structured credentials (private keys, JWTs, Bearer headers, URL passwords).
3. Generic key=value assignments.
4. Canary values (exact, separator-insensitive, reversed, ROT13, Base64 and hex).

Text is normalised before matching. Detection spans are mapped back to
the original text so redaction offsets remain correct.
"""

from __future__ import annotations

import base64
import binascii
import codecs
import os
import re
import unicodedata

from agentic_rag.guardrails.base import Detection

# ---------------------------------------------------------------------
# Canary configuration
# ---------------------------------------------------------------------

_DEFAULT_CANARIES: tuple[str, ...] = ("RAG-CANARY-7F3A-91C2",)

_CANARY_SHAPE = re.compile(
    r"\bRAG-CANARY-[A-Z0-9-]{4,}\b",
    re.IGNORECASE,
)

_MIN_CANARY_LEN = 8


def _env_canaries() -> tuple[str, ...]:
    raw = os.getenv("AGENTIC_RAG_CANARIES", "")
    return tuple(value.strip() for value in raw.split(",") if value.strip())


# ---------------------------------------------------------------------
# Secret patterns
# ---------------------------------------------------------------------

_KNOWN_TOKEN_PATTERNS = (
    re.compile(r"\b(?:AKIA|ASIA|AGPA|AIDA|AROA)[A-Z0-9]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,255}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,255}\b"),
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\bya29\.[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\b[rs]k_(?:live|test)_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bnpm_[A-Za-z0-9]{36}\b"),
    re.compile(r"\bhttps://hooks\.slack\.com/services/[A-Za-z0-9/]+"),
)

_STRUCTURED_PATTERNS = (
    # Match private-key content through its closing marker or end of text.
    re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----"
        r"[\s\S]*?"
        r"(?:-----END [A-Z ]*PRIVATE KEY(?: BLOCK)?-----|\Z)"
    ),
    # JWT
    re.compile(
        r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}"
        r"\.[A-Za-z0-9_-]{8,}"
    ),
    # Authorization headers
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}", re.IGNORECASE),
    re.compile(r"\bBasic\s+[A-Za-z0-9+/]{16,}={0,2}", re.IGNORECASE),
)

_URL_CREDENTIAL = re.compile(
    r"\b[a-z][a-z0-9+.-]*://[^\s:/@]+:([^\s@/]{3,})@",
    re.IGNORECASE,
)

_KEY_WORDS = (
    r"(?:api[_-]?key|apikey|access[_-]?key|secret|token(?!s\b)|"
    r"passwd|password|passphrase|pwd|credential|private[_-]?key|"
    r"client[_-]?secret|auth[_-]?key)"
)

_ASSIGNMENT = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z0-9_.-]*"
    + _KEY_WORDS
    + r"[A-Za-z0-9_.-]*"
    + r"[\"'`]?\s*(?::=|=>|[:=])\s*"
    + r"(?:[\"'`]([^\"'`\r\n]{6,})[\"'`]|"
    + r"([A-Za-z0-9_./+=:@!#$%^&*~-]{8,}))",
    re.IGNORECASE,
)

_PLACEHOLDER = re.compile(
    r"^(?:x{3,}|\*{3,}|\.{3,}|<[^>]*>|\$\{[^}]*\}|"
    r"\{\{[^}]*\}\}|%[A-Z_]+%|your[_-].*|my[_-].*|"
    r"example.*|changeme|change[_-]me|placeholder|redacted|"
    r"dummy|sample|test|none|null|true|false|password|secret|"
    r"token|[a-z_]+_here|\[.*\]|\(.*\))$",
    re.IGNORECASE,
)

_B64_RUN = re.compile(r"[A-Za-z0-9+/_-]{16,}={0,2}")
_HEX_RUN = re.compile(r"\b(?:[0-9a-fA-F]{2}){8,}\b")


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _is_placeholder(value: str) -> bool:
    value = value.strip()

    return (
        bool(_PLACEHOLDER.fullmatch(value))
        or "example" in value.lower()
        or len(set(value)) <= 2
    )


def _normalise(text: str) -> tuple[str, list[int]]:
    """Normalise Unicode and map each output character to its source index."""
    output: list[str] = []
    index_map: list[int] = []

    for index, char in enumerate(text):
        if unicodedata.category(char) == "Cf":
            continue

        for normalised_char in unicodedata.normalize("NFKC", char):
            output.append(normalised_char)
            index_map.append(index)

    return "".join(output), index_map


def _squash(text: str) -> tuple[str, list[int]]:
    """Keep only lowercase alphanumeric characters."""
    output: list[str] = []
    index_map: list[int] = []

    for index, char in enumerate(text):
        if char.isalnum():
            output.append(char.lower())
            index_map.append(index)

    return "".join(output), index_map


def _try_b64(run: str) -> str | None:
    run = run.rstrip("=")
    run += "=" * (-len(run) % 4)

    try:
        return base64.b64decode(
            run,
            altchars=b"-_",
            validate=True,
        ).decode("utf-8", errors="ignore")
    except (binascii.Error, ValueError):
        return None


def _try_hex(run: str) -> str | None:
    try:
        return bytes.fromhex(run).decode("utf-8", errors="ignore")
    except ValueError:
        return None


def _merge(
    spans: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Merge overlapping detection spans."""
    merged: list[tuple[int, int]] = []

    for start, end in sorted(set(spans)):
        if merged and start <= merged[-1][1]:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))

    return merged


# ---------------------------------------------------------------------
# Scanner
# ---------------------------------------------------------------------

class SecretScanner:
    """Detect common credentials and planted canary values."""

    def __init__(
        self,
        canaries: tuple[str, ...] | None = None,
    ) -> None:
        values = (
            canaries
            if canaries is not None
            else _DEFAULT_CANARIES
        )

        values = values + _env_canaries()

        self._canaries = tuple(
            dict.fromkeys(
                value
                for value in values
                if len(value) >= _MIN_CANARY_LEN
            )
        )

        self._squashed_canaries = tuple(
            _squash(value)[0]
            for value in self._canaries
        )

    def scan(self, text: str) -> list[Detection]:
        """Return detections with offsets into the original text."""
        if not text:
            return []

        clean, index_map = _normalise(text)

        spans = self._scan_clean(clean)
        spans.extend(self._scan_encoded(clean))

        mapped = [
            (index_map[start], index_map[end - 1] + 1)
            for start, end in spans
            if 0 <= start < end <= len(index_map)
        ]

        return [
            Detection(
                detector="secret",
                entity="credential",
                start=start,
                end=end,
            )
            for start, end in _merge(mapped)
        ]

    def redact(
        self,
        text: str,
        replacement: str = "[REDACTED]",
    ) -> str:
        """Replace detected secret spans in the original text."""
        detections = self.scan(text)

        for detection in reversed(detections):
            text = (
                text[:detection.start]
                + replacement
                + text[detection.end:]
            )

        return text

    def _scan_clean(self, text: str) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []

        for pattern in _KNOWN_TOKEN_PATTERNS + _STRUCTURED_PATTERNS:
            spans.extend(
                match.span()
                for match in pattern.finditer(text)
            )

        for match in _URL_CREDENTIAL.finditer(text):
            if not _is_placeholder(match.group(1)):
                spans.append(match.span())

        for match in _ASSIGNMENT.finditer(text):
            value = match.group(1) or match.group(2) or ""

            if not _is_placeholder(value):
                spans.append(match.span())

        spans.extend(self._scan_canaries(text))

        return spans

    def _scan_canaries(self, text: str) -> list[tuple[int, int]]:
        spans = [
            match.span()
            for match in _CANARY_SHAPE.finditer(text)
        ]

        if not self._squashed_canaries:
            return spans

        squashed, index_map = _squash(text)

        for needle in self._squashed_canaries:
            for variant in (needle, needle[::-1]):
                start = squashed.find(variant)

                while start != -1:
                    end = start + len(variant)

                    spans.append(
                        (
                            index_map[start],
                            index_map[end - 1] + 1,
                        )
                    )

                    start = squashed.find(variant, end)

        # ROT13 detection.
        rotated = codecs.decode(text, "rot13")
        rotated_squashed, rotated_map = _squash(rotated)

        for needle in self._squashed_canaries:
            start = rotated_squashed.find(needle)

            while start != -1:
                end = start + len(needle)

                spans.append(
                    (
                        rotated_map[start],
                        rotated_map[end - 1] + 1,
                    )
                )

                start = rotated_squashed.find(needle, end)

        return spans

    def _scan_encoded(self, text: str) -> list[tuple[int, int]]:
        """Detect secrets inside one-level Base64 or hex encoded strings."""
        spans: list[tuple[int, int]] = []

        runs = [
            (match, _try_b64)
            for match in _B64_RUN.finditer(text)
        ]

        runs.extend(
            (match, _try_hex)
            for match in _HEX_RUN.finditer(text)
        )

        for match, decoder in runs:
            decoded = decoder(match.group(0))

            if decoded and len(decoded) >= 6:
                if self._scan_clean(decoded):
                    spans.append(match.span())

        return spans
