"""Mask secret VALUES in text that is shown to a model or written to a log.

A patch/write diff is returned to the model and echoed into task logs. A diff
hunk carries three lines of CONTEXT around every edit, so editing a line that
merely sits next to ``LITELLM_API_KEY=`` publishes the key (t_9fc44c72: a live
LiteLLM key and four further secrets reached world-readable forge logs this way).

Mask the value, keep the key name and the line's shape: the reader still sees
WHICH line holds a secret and that it changed, but never the secret itself.
Masking is idempotent, so re-diffing an already-masked file is a no-op.

Two limits keep ordinary code readable (t_f92d7e27: 24 of 6,334 lines of a real
patch came back mangled, so a worker could not see what the patch did):

* a keyword only counts as a whole TOKEN of the name -- ``monkeypatch``,
  ``keymap``, ``keys`` and ``KANBAN_ENV_KEYS`` are code, while
  ``LITELLM_API_KEY``, ``apiKey`` and a bare ``PASSWORD`` name secrets;
* an UNQUOTED right-hand side that is a Python expression rather than a value is
  left alone -- ``key=lambda r: ...``, ``key: Any)``, ``rec[key] for key in
  keys``, ``dict(key=name, token=x)``. A secret in configuration is an opaque
  token: no brackets, no lambda, no trailing comma with code after it. Inside
  code an unquoted right-hand side is a reference, never a literal -- and a
  quoted literal is still masked.
"""

import re

_PLACEHOLDER = "<REDACTED>"
_SK_REDACTED = "sk-REDACTED"

# Bare token shapes worth masking wherever they appear.
_SK = re.compile(r"\bsk-[A-Za-z0-9._\-]{12,}")
_BEARER = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-]{12,}")

# Name fragments that advertise a credential.
_KEYWORDS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "SYNC_ID", "CREDENTIAL")

# NAME = value / NAME: value, where NAME *may* advertise a credential. The leading
# identifier is optional so a bare ``PASSWORD=``/``SECRET:`` matches, and an
# optional quote after NAME covers JSON-style ``"API_KEY": "..."`` keys. A
# candidate only gets masked once ``_credential_keyword`` agrees that the keyword
# stands as a token inside the name.
_CANDIDATE = re.compile(
    r"(?P<name>(?:[A-Za-z_][\w.-]*)?(?:" + "|".join(_KEYWORDS) + r")[\w.-]*)"
    r"(?P<sep>[\"']?\s*[=:]\s*)",
    re.IGNORECASE)

# A value that is already a placeholder, a reference, or not a secret at all.
_SKIP_VALUE = re.compile(r"^(?:\$.*|<.*|\*+|x{4,}|\.+|none|null|true|false|sk-REDACTED)$", re.IGNORECASE)

# An unquoted right-hand side that is Python rather than a value.
_CODE_VALUE = re.compile(r"\blambda\b|[()\[\]{}]")

# Python that carries on after the value on the same line: a comprehension or a
# conditional (``key: value for key, value in items``).
_CODE_TAIL = re.compile(r"^\s*(?:for|in|if|elif|else|and|or|not|lambda|await|yield)\b")

_SKIP_NAME_SUFFIX = ("_FILE", "_PATH", "_DIR", "_NAME", "_URL")


def _credential_keyword(name: str) -> str | None:
    """The credential keyword ``name`` carries as a whole token, else ``None``.

    A keyword buried in an ordinary identifier is not a credential name:
    ``monkeypatch``, ``keymap``, ``keys`` and ``KANBAN_ENV_KEYS`` must reach the
    reader unchanged. Left boundary: start of the name, a non-alphanumeric
    (``_``, ``.``, ``-``), or a camelCase hump (``apiKey``). Right boundary: end
    of the name or a non-alphanumeric, so ``_FILE``/``_PATH`` suffixes still
    resolve to ``_SKIP_NAME_SUFFIX`` while ``KEYS``/``keymap`` stay code.
    """
    upper = name.upper()
    for keyword in _KEYWORDS:
        start = upper.find(keyword)
        while start != -1:
            end = start + len(keyword)
            before = name[start - 1] if start else ""
            after = name[end] if end < len(name) else ""
            if not (after and after.isalnum()):
                left_ok = (not before or not before.isalnum()
                           or (before.islower() and not name[start].islower()))
                if left_ok:
                    return keyword
            start = upper.find(keyword, start + 1)
    return None


def _split_value(rest: str) -> tuple[str, str, str]:
    """``(quote, value, trailing)`` for the RHS of an assignment."""
    # Tuple membership, not ``rest[:1] in "\"'"``: the empty string is a substring of
    # everything, so an assignment ending at the delimiter (`` PASSWORD=``, ``token:``)
    # took the quote branch and indexed ``rest[0]`` on an empty string.
    if rest[:1] in ('"', "'"):
        q = rest[0]
        end = rest.find(q, 1)
        if end > 0:
            return q, rest[1:end], rest[end + 1:]
        return q, rest[1:], ""
    m = re.match(r"([^\s#]+)(.*)$", rest, re.DOTALL)
    if not m:
        return "", "", rest
    return "", m.group(1), m.group(2)


def _maskable(value: str, quote: str, trailing: str) -> bool:
    """True when ``value`` is a secret literal rather than code or a reference."""
    stripped = value.strip()
    if not stripped or _SKIP_VALUE.match(stripped) or stripped.startswith(("/", "~")):
        return False
    if quote:
        return True
    if _CODE_VALUE.search(stripped):
        return False
    if _CODE_TAIL.match(trailing):
        return False
    return not (stripped.endswith(",") and trailing.strip())


def _redact_line(line: str) -> str:
    out: list[str] = []
    cursor = 0
    # Every candidate on the line, left to right: a rejected ``key=`` must not
    # shadow a real credential later on the same line.
    for match in _CANDIDATE.finditer(line):
        if match.end() <= cursor:
            continue
        name = match.group("name")
        if _credential_keyword(name) is None or name.upper().endswith(_SKIP_NAME_SUFFIX):
            continue
        rest = line[match.end():]
        quote, value, trailing = _split_value(rest)
        if not _maskable(value, quote, trailing):
            continue
        consumed = len(rest) - len(trailing)
        placeholder = _SK_REDACTED if value.strip().startswith("sk-") else _PLACEHOLDER
        out.append(line[cursor:match.end()])
        out.append(quote + placeholder + quote)
        cursor = match.end() + consumed
    out.append(line[cursor:])
    masked = "".join(out)
    masked = _SK.sub(_SK_REDACTED, masked)
    return _BEARER.sub(r"\1" + _PLACEHOLDER, masked)


def redact_secret_values(text: str) -> str:
    """Return ``text`` with credential values masked, structure preserved."""
    if not text:
        return text
    return "\n".join(_redact_line(line) for line in text.split("\n"))
