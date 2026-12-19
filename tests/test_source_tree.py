from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "tools" / "check_source_tree.py"


class SourceTreeTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        self.git("init", "-q")
        self.git("config", "user.email", "fixture@example.invalid")
        self.git("config", "user.name", "Synthetic fixture")
        self.git("config", "commit.gpgSign", "false")
        # Only this temporary repository receives a local hook configuration.
        self.git("config", "core.hooksPath", ".githooks")
        for rel in ("tools/check_source_tree.py", ".githooks/pre-commit", ".githooks/pre-push", ".gitignore"):
            file = self.repo / rel
            file.parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / rel, file)
            if rel.startswith(".githooks"):
                file.chmod(0o755)
        self.git("add", ".")
        self.git("commit", "-qm", "source fixture")

    def git(self, *args, ok=True):
        result = subprocess.run(["git", *args], cwd=self.repo, capture_output=True)
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
        return result

    def gate(self, *args, text=""):
        return subprocess.run([sys.executable, "-B", str(GATE), *args], cwd=self.repo,
                              input=text, text=True, capture_output=True)

    def stage(self, path, data):
        file = self.repo / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
        self.git("add", "-f", "--", path)
        return file

    def test_commit_checks_index_not_working_file(self):
        self.stage("docs/brief-v9.0.md", b"symbol,date,close\nTEST,2001-01-01,10\n").write_text(
            "# Synthetic design note\n", encoding="utf-8")
        blocked = self.git("commit", "-qm", "should fail", ok=False)
        self.assertNotEqual(blocked.returncode, 0)
        self.assertIn(b"market, sample, prediction or account table", blocked.stderr)
        self.git("add", "--", "docs/brief-v9.0.md")
        self.git("commit", "-qm", "source note")
        self.assertEqual(self.gate("--history", "HEAD").returncode, 0)

    def test_excluded_path_binary_pointer_and_symlink(self):
        self.stage("var/results/report.csv", b"synthetic")
        self.stage("tickmark/hidden.py", b"PAR1" + bytes(4097))
        self.stage("docs/brief-v9.1.md", b"version https://git-lfs.github.com/spec/v1\n")
        self.stage("config/project.json", b'[{"symbol":"TEST"}]\n')
        blob = self.git("rev-parse", ":docs/brief-v9.1.md").stdout.decode().strip()
        self.git("update-index", "--add", "--cacheinfo", "120000," + blob + ",tests/link.py")
        result = self.gate()
        self.assertNotEqual(result.returncode, 0)
        for path in ("var/results/report.csv", "tickmark/hidden.py", "docs/brief-v9.1.md",
                     "config/project.json", "tests/link.py"):
            self.assertIn(path, result.stderr)

    def test_only_reviewed_native_sources_are_publishable(self):
        native = "tickmark/t4_v3_kernel.cpp"
        self.stage(native, b"int kernel() { return 0; }\n")
        self.git("commit", "-qm", "synthetic native source")
        self.assertEqual(self.gate("--history", "HEAD").returncode, 0)
        self.stage("tickmark/t4_v3_unreviewed.cpp", b"int x;\n")
        self.stage(native, b"symbol,date,close\nTEST,2001-01-01,10\n")
        result = self.gate()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unreviewed.cpp", result.stderr)
        self.assertIn("market, sample, prediction or account table", result.stderr)

    def test_outgoing_history_detects_deleted_artifact(self):
        self.stage("analysis/private.md", b"synthetic")
        self.git("-c", "core.hooksPath=unused", "commit", "-qm", "synthetic forbidden artifact")
        self.git("rm", "--", "analysis/private.md")
        self.git("commit", "-qm", "drop artifact")
        head = self.git("rev-parse", "HEAD").stdout.decode().strip()
        lines = "refs/heads/local " + head + " refs/heads/remote " + "0" * len(head) + "\n"
        self.assertEqual(self.gate().returncode, 0)
        result = self.gate("--pre-push", text=lines)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("analysis/private.md", result.stderr)
