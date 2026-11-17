"""Masking of secret VALUES in the diffs the patch tool shows and logs.

A unified diff carries three lines of context around every edit, so editing a
line that merely sits next to ``LITELLM_API_KEY=`` published the key into the
model's tool result and from there into world-readable task logs (t_9fc44c72).
``tools/secret_redaction.py`` masks the VALUE and keeps the line's shape.
"""

from tools.file_operations import ShellFileOperations
from tools.patch_parser import _unified_diff as v4a_unified_diff
from tools.secret_redaction import redact_secret_values

SECRET = "NOT-A-REAL-KEY-fixture-0001"

OLD = f"A=1\nLITELLM_API_KEY={SECRET}\nB=2\nC=3\n"
NEW = OLD.replace("C=3", "C=4")


def test_assignment_value_masked():
    assert redact_secret_values(f"LITELLM_API_KEY={SECRET}") == "LITELLM_API_KEY=<REDACTED>"


def test_colon_form_value_masked():
    out = redact_secret_values(f"MATRIX_PASSWORD: {SECRET}")
    assert SECRET not in out
    assert out == "MATRIX_PASSWORD: <REDACTED>"


def test_context_line_keeps_its_shape():
    # diff context lines start with a single space; that must survive
    out = redact_secret_values(f" LITELLM_API_KEY={SECRET}")
    assert out == " LITELLM_API_KEY=<REDACTED>"
    assert SECRET not in out


def test_removed_and_added_lines_both_masked():
    out = redact_secret_values(f"-MATRIX_PASSWORD={SECRET}\n+MATRIX_PASSWORD={SECRET}2")
    assert "-MATRIX_PASSWORD=<REDACTED>" in out
    assert "+MATRIX_PASSWORD=<REDACTED>" in out
    assert SECRET not in out.replace("REDACTED", "")


def test_quoted_value_masked_and_quotes_kept():
    assert redact_secret_values('MATRIX_PASSWORD="hunter2"') == 'MATRIX_PASSWORD="<REDACTED>"'
    assert redact_secret_values("MATRIX_PASSWORD='hunter2'") == "MATRIX_PASSWORD='<REDACTED>'"


def test_trailing_comment_kept():
    out = redact_secret_values(f"ACTUAL_SERVER_PASSWORD={SECRET}  # prod")
    assert out == "ACTUAL_SERVER_PASSWORD=<REDACTED>  # prod"


def test_path_like_names_exempt():
    for line in (
        "LITELLM_API_KEY_FILE=/etc/hermes/litellm.key",
        "REMOTE_SYNC_KEY_PATH=/home/hermes/.ssh/id_ed25519",
        "SECRET_DIR=/etc/secrets",
        "TOKEN_URL=https://auth.example/oauth/token",
        "API_KEY_NAME=production",
    ):
        assert redact_secret_values(line) == line, line


def test_reference_placeholder_and_boolean_values_untouched():
    for value in ("$LITELLM_API_KEY", "${API_KEY}", "<your-key-here>", "***", "xxxx", "none", "true", "false"):
        line = f"API_KEY={value}"
        assert redact_secret_values(line) == line, line


def test_sk_token_masked_anywhere():
    tok = "sk-" + "a1B2c3D4e5F6g7H8"
    out = redact_secret_values(f'curl -H "x-api-key: {tok}"')
    assert tok not in out
    assert "sk-REDACTED" in out


def test_bearer_token_masked():
    tok = "abcdefghijklmnopqrst"
    out = redact_secret_values(f"Authorization: Bearer {tok}")
    assert tok not in out
    assert "Bearer <REDACTED>" in out


def test_non_secret_lines_untouched():
    text = "FOO=bar\nDEBUG=true\nname: service\n-C=3\n+C=4"
    assert redact_secret_values(text) == text


def test_idempotent():
    once = redact_secret_values(f" LITELLM_API_KEY={SECRET}\n-password: {SECRET}\n")
    assert SECRET not in once
    assert redact_secret_values(once) == once


def test_empty_and_blank():
    assert redact_secret_values("") == ""
    assert redact_secret_values("\n\n") == "\n\n"


def test_line_count_preserved():
    text = "\n".join(f"X{i}=1" for i in range(5)) + "\n"
    assert redact_secret_values(text).count("\n") == text.count("\n")


def test_bare_keyword_names_masked():
    """A name that IS the keyword (no prefix) must mask too."""
    for name in ("PASSWORD", "SECRET", "TOKEN", "KEY", "SYNC_ID", "CREDENTIAL"):
        out = redact_secret_values(f"{name}={SECRET}")
        assert out == f"{name}=<REDACTED>", out


def test_bare_keyword_name_on_context_and_marker_lines_masked():
    for prefix in (" ", "-", "+"):
        out = redact_secret_values(f"{prefix}PASSWORD={SECRET}")
        assert out == f"{prefix}PASSWORD=<REDACTED>", out


def test_export_and_spaced_assignment_masked():
    assert redact_secret_values(f"export PASSWORD={SECRET}") == "export PASSWORD=<REDACTED>"
    assert redact_secret_values(f"PASSWORD = {SECRET}") == "PASSWORD = <REDACTED>"


def test_json_style_quoted_key_masked():
    out = redact_secret_values('  "ACTUAL_SERVER_PASSWORD": "' + SECRET + '",')
    assert out == '  "ACTUAL_SERVER_PASSWORD": "<REDACTED>",'
    out = redact_secret_values('{"apiKey": "' + SECRET + '"}')
    assert SECRET not in out and '"<REDACTED>"' in out


def test_json_style_masking_is_idempotent():
    once = redact_secret_values('"apiKey": "' + SECRET + '"')
    assert SECRET not in once
    assert redact_secret_values(once) == once


def test_v4a_unified_diff_masks_context_secret():
    """The V4A applier's diff (``apply_v4a_operations``) must not leak context."""
    diff = v4a_unified_diff("repro.env", OLD, NEW)
    assert SECRET not in diff
    assert "LITELLM_API_KEY=<REDACTED>" in diff
    assert "-C=3" in diff and "+C=4" in diff


def test_shell_file_operations_unified_diff_masks_context_secret():
    """``patch_replace``'s diff must not leak context. ``_unified_diff`` uses no self."""
    diff = ShellFileOperations._unified_diff(None, OLD, NEW, "repro.env")
    assert SECRET not in diff
    assert "LITELLM_API_KEY=<REDACTED>" in diff
    assert "-C=3" in diff and "+C=4" in diff


def test_v4a_deletion_diff_masked():
    diff = v4a_unified_diff("repro.env", OLD, None)
    assert SECRET not in diff
    assert "LITELLM_API_KEY=<REDACTED>" in diff


def test_assignment_ending_at_delimiter_does_not_crash():
    """A line that stops at the ``=``/``:`` has an EMPTY value. ``rest[:1] in '"\\''``
    is True for the empty string (it is a substring of everything), so this used to
    take the quote branch and index ``rest[0]`` — IndexError on any diff hunk that
    ended a credential-named line at its delimiter, i.e. the patch tool crashed."""
    for line in ("PASSWORD=", " PASSWORD=", "+KEY=", "-token:", " secret:", "export CREDENTIAL="):
        assert redact_secret_values(line) == line


def test_diff_hunk_with_bare_delimiter_line_survives():
    """Same shape end to end: a hunk whose context includes a name with no value."""
    old = "A=1\nPASSWORD=\nB=2\nC=3\n"
    new = "A=1\nPASSWORD=\nB=2\nC=4\n"
    ops = ShellFileOperations.__new__(ShellFileOperations)   # _unified_diff uses no self
    diff = ops._unified_diff(old, new, "repro.env")
    assert "-C=3" in diff and "+C=4" in diff
    assert "PASSWORD=" in diff


# --- t_f92d7e27: the mask must not eat ordinary code -------------------------

def test_ordinary_code_keywords_are_not_credential_names():
    """A keyword buried in an identifier is code, not a credential name.

    Every line here is taken from a real patch whose diff came back mangled
    (``monkeypatch: <REDACTED>``), so a worker could not read what had changed.
    """
    for line in (
        '     return list(reversed(sorted(runs, key=lambda r: _task_field(r, "id", 0))))',
        "+    kanban_home: Path, monkeypatch: pytest.MonkeyPatch,",
        "+    keymap = {",
        " KANBAN_ENV_KEYS: tuple[str, ...] = (",
        '_OBSERVATION_KEYS = ("oom_kill_observed", "death_signal", "death_evidence")',
        "_NI_SECTION_KEYS = {",
        "_runtime_platform_keys: set[str] = set()",
        "def set_owned_platform_keys(keys: Optional[Iterable[Any]]) -> None:",
        "def _remember_runtime_platform_key(key: Any) -> None:",
        "    payload.update({key: current_record[key] for key in current_record})",
        "    {key: value for key, value in platforms.items()}",
        '-    session_key = env("HERMES_SESSION_KEY", "") or os.environ.get(key, "")',
        " MONKEY=1",
        " keys = sorted(d)",
    ):
        assert redact_secret_values(line) == line, line


def test_the_leaked_credential_forms_still_mask():
    """t_9fc44c72's names are why the mask exists: no tightening may lose them."""
    for name in ("LITELLM_API_KEY", "API_SERVER_KEY", "MATRIX_PASSWORD",
                 "ACTUAL_SERVER_PASSWORD", "FIRECRAWL_API_KEY", "apiKey"):
        for sep in ("=", ": "):
            out = redact_secret_values(f"{name}{sep}{SECRET}")
            assert SECRET not in out, out
            assert "<REDACTED>" in out, out


def test_prefixed_camel_case_and_bare_names_still_mask():
    assert redact_secret_values(f"signing_key={SECRET}") == "signing_key=<REDACTED>"
    assert redact_secret_values(f"private-key={SECRET}") == "private-key=<REDACTED>"
    assert redact_secret_values(f"mySecret: {SECRET}") == "mySecret: <REDACTED>"


def test_rejected_candidate_does_not_shadow_the_line():
    """The first candidate on a line may be code; a real credential behind it
    must still be masked (one match per line would have leaked it)."""
    out = redact_secret_values(f"key=name, API_SERVER_KEY={SECRET}")
    assert SECRET not in out, out
    assert out.startswith("key=name, ")


def test_quoted_python_value_is_still_a_literal():
    """The code-shaped exemption is for UNQUOTED right-hand sides only."""
    assert redact_secret_values('token="' + SECRET + '"') == 'token="<REDACTED>"'

