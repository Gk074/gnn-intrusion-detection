"""Structural and IEEEtran LaTeX validator for reports/part2/ieee_section/."""

from __future__ import annotations

from pathlib import Path
import re
import sys
from typing import List


ROOT = Path(__file__).resolve().parents[1]
IEEE_DIR = ROOT / "reports" / "part2" / "ieee_section"


def _strip_comments(text: str) -> str:
    out_lines: List[str] = []
    for line in text.splitlines():
        # Strip unescaped % comments while keeping escaped \%
        m = re.search(r"(?<!\\)%", line)
        out_lines.append(line[: m.start()] if m else line)
    return "\n".join(out_lines)


def verify_tex_file(tex_path: Path) -> List[str]:
    errors: List[str] = []
    raw = tex_path.read_text(encoding="utf-8")
    text = _strip_comments(raw)

    if "`" in text:
        errors.append(f"{tex_path.name}: contains Markdown backtick '`'")

    # Check balanced braces (outside escaped \{ and \})
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                errors.append(f"{tex_path.name}: unmatched closing brace at char {i}")
                break
        i += 1
    if depth != 0:
        errors.append(f"{tex_path.name}: unbalanced braces (final depth={depth})")

    # Check \begin{env} ... \end{env} stack
    stack: List[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", text):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack or stack[-1] != env:
                errors.append(f"{tex_path.name}: mismatched \\end{{{env}}} (stack={stack})")
            else:
                stack.pop()
    if stack:
        errors.append(f"{tex_path.name}: unclosed environments {stack}")

    # Verify \input{...} and \includegraphics{...} paths exist relative to IEEE_DIR
    for m in re.finditer(r"\\input\{([^}]+)\}", text):
        target = IEEE_DIR / m.group(1)
        if not target.is_file():
            errors.append(f"{tex_path.name}: missing \\input target {target}")
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
        target = IEEE_DIR / m.group(1)
        if not target.is_file():
            errors.append(f"{tex_path.name}: missing \\includegraphics target {target}")

    # Verify tabular column counts match spec
    for m in re.finditer(r"\\begin\{tabular\}\{([^}]+)\}(.*?)\\end\{tabular\}", text, flags=re.S):
        col_spec = re.sub(r"[^lrcp]", "", m.group(1))
        n_cols = len(col_spec)
        body = m.group(2)
        for row_idx, r_line in enumerate(body.split(r"\\")[:-1], start=1):
            clean = r_line.strip()
            for token in (r"\toprule", r"\midrule", r"\bottomrule"):
                clean = clean.replace(token, "").strip()
            if not clean:
                continue
            # Count unescaped ampersands
            amps = len(re.findall(r"(?<!\\)&", clean))
            if amps + 1 != n_cols:
                errors.append(
                    f"{tex_path.name}: tabular row {row_idx} has {amps + 1} cols, expected {n_cols}: {clean[:60]}"
                )

    return errors


def main() -> None:
    tex_files = sorted(IEEE_DIR.rglob("*.tex"))
    if not tex_files:
        raise SystemExit(f"No .tex files found under {IEEE_DIR}")
    all_errors: List[str] = []
    for p in tex_files:
        all_errors.extend(verify_tex_file(p))
    if all_errors:
        for err in all_errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        raise SystemExit(1)
    print(f"Verified {len(tex_files)} IEEEtran .tex files: 0 syntax, path, brace, or column errors.")


if __name__ == "__main__":
    main()
