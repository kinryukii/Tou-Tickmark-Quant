"""Check the Git index or outgoing commit trees against the public source inventory."""
import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import PurePosixPath


ROOT_FILES = {
    ".gitattributes", ".gitignore", "README.md", "AGENTS.md", "requirements.txt",
    ".githooks/pre-commit", ".githooks/pre-push", ".github/workflows/source-tree.yml",
    "config/project.json", "docs/data-contract.md", "docs/target-contracts.md",
}
# Only reviewed T4 native kernels belong here. Other .cpp paths stay excluded.
NATIVE_SOURCES = {
    "tickmark/t4_tech_r20.cpp", "tickmark/t4_tech_r23.cpp",
    "tickmark/t4_tech_r24.cpp", "tickmark/t4_tech_r27.cpp",
    "tickmark/t4_v3_calibration.cpp", "tickmark/t4_v3_child.cpp",
    "tickmark/t4_v3_compact.cpp", "tickmark/t4_v3_cross.cpp",
    "tickmark/t4_v3_fast103.cpp", "tickmark/t4_v3_fast111.cpp",
    "tickmark/t4_v3_fast114.cpp", "tickmark/t4_v3_fast144.cpp",
    "tickmark/t4_v3_fast27.cpp", "tickmark/t4_v3_fast29.cpp",
    "tickmark/t4_v3_fast84.cpp", "tickmark/t4_v3_fast85.cpp",
    "tickmark/t4_v3_fast86.cpp", "tickmark/t4_v3_fast87.cpp",
    "tickmark/t4_v3_fast88.cpp", "tickmark/t4_v3_fast89.cpp",
    "tickmark/t4_v3_fast9.cpp", "tickmark/t4_v3_fast90.cpp",
    "tickmark/t4_v3_fast93.cpp", "tickmark/t4_v3_kernel.cpp",
    "tickmark/t4_v3_reduce.cpp", "tickmark/t4_v3_resample.cpp",
    "tickmark/t4_v3_rowindex.cpp", "tickmark/t4_v3_simd.cpp",
    "tickmark/t4_v3_stop.cpp", "tickmark/t4_v3_strips.cpp",
    "tickmark/t4_v3_upper.cpp", "tickmark/t4_wide_native.cpp",
}
# Add a reviewed design document to this inventory when the project adopts it.
BRIEF = re.compile(r"docs/brief-v[0-9]+(?:\.[0-9]+)+\.md\Z")
REGULAR_MODES = {b"100644", b"100755"}
TABLE_KEYS = (
    {"open", "high", "low", "close"}, {"asset", "decision_at", "prediction"},
    {"sample_id", "decision_at", "end_at"}, {"order_id", "filled_quantity", "execution_price"},
    {"cusip", "quarter", "rank"}, {"nav_gross", "nav_after_cost", "nav_after_tax"},
    {"date", "symbol", "close"}, {"date", "ticker", "close"}, {"timestamp", "symbol", "volume"},
)
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
BINARY_START = (b"PAR1", b"ARROW1", b"PK\x03\x04", b"SQLite format 3\x00",
                b"\x93NUMPY", b"%PDF-", b"\x1f\x8b", b"\x7fELF")


def allowed_path(path):
    if path in ROOT_FILES or path in NATIVE_SOURCES or BRIEF.fullmatch(path):
        return True
    p = PurePosixPath(path)
    return (len(p.parts) >= 2 and p.parts[0] in {"tickmark", "tests", "tools"}
            and p.suffix == ".py" and all(NAME.fullmatch(s) for s in (*p.parts[1:-1], p.stem)))


def check_text(data):
    if data.startswith(BINARY_START) or any(c < 32 and c not in (9, 10, 13) for c in data):
        return "binary content in a source file"
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return "source text must be UTF-8"
    if text.startswith("version https://git-lfs.github.com/spec/v1"):
        return "generated payload or Git LFS pointer"
    # Inspect raw table headers; a Python expression or explanatory Markdown paragraph
    # containing field names is not a table. Source fixtures stay in generator code.
    for line in text.splitlines():
        for sep in (",", "\t", ";"):
            if sep not in line:
                continue
            keys = {v.strip().strip("\"'").lower() for v in line.split(sep)}
            if all(NAME.fullmatch(k) for k in keys) and any(s <= keys for s in TABLE_KEYS):
                return "market, sample, prediction or account table in source"
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                record = json.loads(stripped)
            except (ValueError, RecursionError):
                continue
            if isinstance(record, dict) and any(s <= set(record) for s in TABLE_KEYS):
                return "machine-readable data or result row embedded in text"
    return None


def check_content(path, data):
    problem = check_text(data)
    if problem:
        return problem
    text = data.decode("utf-8-sig")
    if path.endswith(".py"):
        try:
            ast.parse(text)
        except (SyntaxError, ValueError):
            return "Python source does not parse"
    if path == "config/project.json":
        try:
            obj = json.loads(text)
        except (ValueError, RecursionError):
            return "invalid project JSON"
        if not isinstance(obj, dict):
            return "project configuration must be an object"
        pending = [obj]
        while pending:
            item = pending.pop()
            if isinstance(item, dict):
                if any(s <= set(item) for s in TABLE_KEYS):
                    return "dataset or result record embedded in project configuration"
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)
    return None


def git(*args):
    return subprocess.check_output(["git", *args])


def check_blob(path, oid):
    # Reject recognizable binary or tabular content without materializing a whole disguised file.
    with subprocess.Popen(["git", "cat-file", "blob", oid], stdout=subprocess.PIPE) as proc:
        prefix = proc.stdout.read(4096)
        # Check only complete lines here. The full text pass validates UTF-8 at chunk boundaries.
        complete = prefix[:prefix.rfind(b"\n") + 1] if len(prefix) == 4096 else prefix
        if prefix.startswith(BINARY_START) or any(c < 32 and c not in (9, 10, 13) for c in prefix):
            proc.kill()
            return "binary content in a source file"
        problem = check_text(complete)
        if problem:
            proc.kill()
            return problem
        rest = proc.stdout.read()
        if proc.wait():
            raise ValueError("unable to verify staged blob " + oid)
    return check_content(path, prefix + rest)


def entries(records, index):
    for row in records.split(b"\0"):
        if row:
            header, raw_path = row.split(b"\t", 1)
            mode, middle, last = header.split()
            if index and last != b"0":
                raise ValueError("unmerged index; resolve the conflict before committing")
            yield mode, (middle if index else last).decode("ascii"), raw_path.decode("utf-8")


def check(records, checked):
    errors = []
    for mode, oid, path in records:
        # Never open an excluded payload, symlink, submodule or an untracked working file.
        if not allowed_path(path) or mode not in REGULAR_MODES:
            errors.append(f"{path!r}: outside the regular public source inventory")
            continue
        kind = "python" if path.endswith(".py") else "config" if path.endswith(".json") else "text"
        key = (oid, kind)
        if key not in checked:
            reason = check_blob(path, oid)
            checked[key] = reason
        if checked[key]:
            errors.append(f"{path!r}: {checked[key]}")
    return errors


def history_trees(revisions):
    seen = set()
    for rev in revisions:
        commit = git("rev-parse", "--verify", "--end-of-options", rev + "^{commit}").decode().strip()
        for raw in git("rev-list", "--no-commit-header", "--format=%T", commit).splitlines():
            tree = raw.decode("ascii")
            if tree not in seen:
                seen.add(tree)
                yield tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--history", metavar="REV", help="check the complete history of a revision")
    mode.add_argument("--pre-push", action="store_true", help="read the pre-push ref list from stdin")
    args = parser.parse_args()
    checked = {}
    try:
        if args.pre_push or args.history:
            revisions = []
            if args.pre_push:
                for line in sys.stdin:
                    _, local_id, _, _ = line.split()
                    if set(local_id) != {"0"}:
                        revisions.append(local_id)
            else:
                revisions.append(args.history)
            if revisions and git("rev-parse", "--is-shallow-repository").strip() == b"true":
                raise ValueError("full history check requires a non-shallow repository")
            for tree in history_trees(revisions):
                problems = check(entries(git("ls-tree", "-r", "-z", tree), False), checked)
                if problems:
                    raise ValueError("tree " + tree + "\n" + "\n".join(problems))
        else:
            problems = check(entries(git("ls-files", "--stage", "-z", "--full-name"), True), checked)
            if problems:
                raise ValueError("\n".join(problems))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print("Source-only Git check failed:", str(exc), file=sys.stderr)
        return 1
    print("Source-only Git check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
