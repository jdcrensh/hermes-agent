"""Mask secret VALUES in text that is shown to a model or written to a log.

A patch/write diff is returned to the model and echoed into task logs. A diff
hunk carries three lines of CONTEXT around every edit, so editing a line that
merely sits next to ``LITELLM_API_KEY=`` publishes the key (t_9fc44c72: a live
LiteLLM key and four further secrets reached world-readable forge logs this way).

Mask the value, keep the key name and the line's shape: the reader still sees
WHICH line holds a secret and that it changed, but never the secret itself.
Masking is idempotent, so re-diffing an already-masked file is a no-op.
"""

import re

_PLACEHOLDER = "<REDACTED>"
_SK_REDACTED = "sk-REDACTED"

# Bare token shapes worth masking wherever they appear.
_SK = re.compile(r"\bsk-[A-Za-z0-9._\-]{12,}")
_BEARER = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-]{12,}")

# NAME = value / NAME: value, where NAME advertises a credential. The leading
# identifier is optional so a bare ``PASSWORD=``/``SECRET:`` matches, and an
# optional quote after NAME covers JSON-style ``"API_KEY": "..."`` keys.
_ASSIGN = re.compile(
    r"(?P<pre>^.*?)"
    r"(?P<name>(?:[A-Za-z_][\w.-]*)?(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|SYNC_ID|CREDENTIAL)[\w.-]*)"
    r"(?P<sep>[\"']?\s*[=:]\s*)"
    r"(?P<rest>.*)$",
    re.IGNORECASE)

# A value that is already a placeholder, a reference, or not a secret at all.
_SKIP_VALUE = re.compile(r"^(?:\$.*|<.*|\*+|x{4,}|\.+|none|null|true|false|sk-REDACTED)$", re.IGNORECASE)
_SKIP_NAME_SUFFIX = ("_FILE", "_PATH", "_DIR", "_NAME", "_URL")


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


def _redact_line(line: str) -> str:
    m = _ASSIGN.match(line)
    if m:
        name = m.group("name")
        if not name.upper().endswith(_SKIP_NAME_SUFFIX):
            quote, value, trailing = _split_value(m.group("rest"))
            stripped = value.strip()
            if stripped and not _SKIP_VALUE.match(stripped) and not stripped.startswith(("/", "~")):
                placeholder = _SK_REDACTED if stripped.startswith("sk-") else _PLACEHOLDER
                line = (m.group("pre") + name + m.group("sep")
                        + quote + placeholder + quote + trailing)
    line = _SK.sub(_SK_REDACTED, line)
    line = _BEARER.sub(r"\1" + _PLACEHOLDER, line)
    return line


def redact_secret_values(text: str) -> str:
    """Return ``text`` with credential values masked, structure preserved."""
    if not text:
        return text
    return "\n".join(_redact_line(line) for line in text.split("\n"))
