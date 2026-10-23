import hashlib
import io
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from server.install_launcher import DEFAULT_TARGET, InstallError, install_launcher, main, repository_entry


class InstallLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "server").mkdir()
        self.entry = self.root / "server" / "dflash_server.py"
        self.entry.write_text("print('versioned server')\n", encoding="utf-8")

    def tearDown(self):
        self.temporary.cleanup()

    def test_repository_entry_and_launcher_point_at_versioned_server(self):
        entry = repository_entry(self.root)
        self.assertEqual(entry, self.entry.resolve())
        target = self.root / "dflash_server.py"
        message = install_launcher(target, entry)
        self.assertIn("dry run", message)
        self.assertFalse(target.exists())

    def test_cli_defaults_to_dry_run(self):
        target = self.root / "dflash_server.py"
        output = io.StringIO()
        with redirect_stdout(output):
            result = main(["--target", str(target)])
        self.assertEqual(result, 0)
        self.assertIn("dry run", output.getvalue())
        self.assertFalse(target.exists())
        self.assertEqual(DEFAULT_TARGET, Path.home() / "moe" / "dflash_server.py")

    def test_dry_run_does_not_write_target_or_backup(self):
        target = self.root / "dflash_server.py"
        original = b"# existing external server\nprint('old')\n"
        target.write_bytes(original)
        target.chmod(0o640)

        result = install_launcher(target, self.entry)

        self.assertIn("dry run", result)
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)
        self.assertFalse(target.with_name(target.name + ".backup").exists())

    def test_explicit_install_requires_hash_and_keeps_exact_exclusive_backup(self):
        target = self.root / "dflash_server.py"
        original = b"exact original bytes\x00\n"
        target.write_bytes(original)
        target.chmod(0o640)
        expected = hashlib.sha256(original).hexdigest()

        with self.assertRaisesRegex(InstallError, "requires --expected-sha256"):
            install_launcher(target, self.entry, install=True)

        result = install_launcher(target, self.entry, install=True, expected_sha256=expected)
        backup = target.with_name(target.name + ".backup")
        self.assertIn("installed launcher", result)
        self.assertEqual(backup.read_bytes(), original)
        self.assertEqual(stat.S_IMODE(backup.stat().st_mode), 0o640)
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)
        installed = target.read_text(encoding="utf-8")
        self.assertIn("runpy.run_path", installed)
        self.assertIn(str(self.entry.resolve()), installed)

        self.assertIn("already installed", install_launcher(target, self.entry, install=True))
        self.assertEqual(backup.read_bytes(), original)

    def test_hash_mismatch_and_existing_backup_refuse_without_replacement(self):
        target = self.root / "dflash_server.py"
        original = b"original content\n"
        target.write_bytes(original)
        wrong_hash = hashlib.sha256(b"different").hexdigest()

        with self.assertRaisesRegex(InstallError, "SHA-256 mismatch"):
            install_launcher(target, self.entry, install=True, expected_sha256=wrong_hash)
        self.assertEqual(target.read_bytes(), original)

        expected = hashlib.sha256(original).hexdigest()
        backup = target.with_name(target.name + ".backup")
        backup.write_bytes(b"preexisting backup")
        with self.assertRaisesRegex(InstallError, "existing backup"):
            install_launcher(target, self.entry, install=True, expected_sha256=expected)
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(backup.read_bytes(), b"preexisting backup")

    def test_new_target_installs_without_backup_and_is_executable(self):
        target = self.root / "new_server.py"
        install_launcher(target, self.entry, install=True)
        self.assertTrue(target.is_file())
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o755)
        self.assertFalse(target.with_name(target.name + ".backup").exists())

    def test_launcher_imports_entry_sibling_from_an_unrelated_working_directory(self):
        sibling = self.root / "sibling_module.py"
        sibling.write_text("VALUE = 'sibling import worked'\n", encoding="utf-8")
        self.entry.write_text("import sibling_module\nprint(sibling_module.VALUE)\n", encoding="utf-8")
        target = self.root / "installed.py"
        install_launcher(target, self.entry, install=True)
        unrelated_cwd = self.root / "elsewhere"
        unrelated_cwd.mkdir()

        result = subprocess.run(
            [sys.executable, str(target)],
            cwd=unrelated_cwd,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("sibling import worked", result.stdout)

    def test_target_equal_to_versioned_entry_is_refused(self):
        original = self.entry.read_bytes()
        with self.assertRaisesRegex(InstallError, "versioned repository entry"):
            install_launcher(self.entry, self.entry, install=True)
        self.assertEqual(self.entry.read_bytes(), original)

    def test_symlink_and_non_regular_targets_are_refused(self):
        target = self.root / "dflash_server.py"
        elsewhere = self.root / "other.py"
        elsewhere.write_text("leave me alone", encoding="utf-8")
        target.symlink_to(elsewhere)
        with self.assertRaisesRegex(InstallError, "symlink target"):
            install_launcher(target, self.entry, install=True)
        self.assertEqual(elsewhere.read_text(encoding="utf-8"), "leave me alone")

        target.unlink()
        target.mkdir()
        with self.assertRaisesRegex(InstallError, "non-regular target"):
            install_launcher(target, self.entry, install=True)

    def test_missing_repository_entry_is_refused(self):
        empty_root = self.root / "empty"
        empty_root.mkdir()
        with self.assertRaisesRegex(InstallError, "does not exist"):
            repository_entry(empty_root)


if __name__ == "__main__":
    unittest.main()
