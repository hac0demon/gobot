#!/usr/bin/env python3
"""Safely replace an external server file with a launcher for this checkout."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import stat
import sys
import uuid
from typing import Optional


DEFAULT_TARGET = Path.home() / "moe" / "dflash_server.py"
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class InstallError(RuntimeError):
    pass


def repository_entry(repo_root: Path) -> Path:
    entry = repo_root / "server" / "dflash_server.py"
    try:
        entry_mode = entry.lstat().st_mode
    except FileNotFoundError as error:
        raise InstallError(f"repository server entry does not exist: {entry}") from error
    if not stat.S_ISREG(entry_mode):
        raise InstallError(f"repository server entry is not a regular file: {entry}")
    return entry.resolve()


def launcher_contents(entry: Path) -> bytes:
    entry_literal = repr(str(entry))
    return (
        "#!/usr/bin/env python3\n"
        '"""Launcher for the versioned Gobot MLX server."""\n'
        "from pathlib import Path\n"
        "import runpy\n"
        "import sys\n"
        f"_entry = Path({entry_literal}).resolve()\n"
        "sys.path.insert(0, str(_entry.parent))\n"
        "runpy.run_path(str(_entry), run_name='__main__')\n"
    ).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def inspect_target(target: Path):
    try:
        target_stat = target.lstat()
    except FileNotFoundError:
        return None, None
    if stat.S_ISLNK(target_stat.st_mode):
        raise InstallError(f"refusing symlink target: {target}")
    if not stat.S_ISREG(target_stat.st_mode):
        raise InstallError(f"refusing non-regular target: {target}")
    try:
        contents = target.read_bytes()
    except OSError as error:
        raise InstallError(f"cannot read target {target}: {error}") from error
    return target_stat, contents


def _write_exclusive(path: Path, contents: bytes, mode: int) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path, flags, mode)
    except FileExistsError as error:
        raise InstallError(f"refusing to overwrite existing backup or temp file: {path}") from error
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as output:
            fd = -1
            output.write(contents)
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        if fd >= 0:
            os.close(fd)
        try:
            path.unlink()
        except OSError:
            pass
        raise


def install_launcher(
    target: Path,
    entry: Path,
    *,
    install: bool = False,
    expected_sha256: Optional[str] = None,
) -> str:
    target = Path(target)
    entry = Path(entry)
    if not entry.is_file() or entry.is_symlink():
        raise InstallError(f"repository server entry must be a regular non-symlink file: {entry}")
    if target.resolve(strict=False) == entry.resolve():
        raise InstallError("target resolves to the versioned repository entry; refusing recursive replacement")
    if not target.parent.is_dir():
        raise InstallError(f"target parent directory does not exist: {target.parent}")
    if expected_sha256 is not None and not SHA256_RE.fullmatch(expected_sha256):
        raise InstallError("--expected-sha256 must contain exactly 64 hexadecimal characters")

    launcher = launcher_contents(entry.resolve())
    target_stat, original = inspect_target(target)
    if original == launcher:
        return f"already installed: {target}"
    if target_stat is None:
        if expected_sha256 is not None:
            raise InstallError("--expected-sha256 was supplied but the target does not exist")
        action = f"create {target} (mode 0755)"
        original_mode = 0o755
    else:
        actual_sha256 = _sha256(original)
        if install and expected_sha256 is None:
            raise InstallError("installing over an existing file requires --expected-sha256")
        if expected_sha256 is not None and actual_sha256.lower() != expected_sha256.lower():
            raise InstallError(f"target SHA-256 mismatch: expected {expected_sha256}, found {actual_sha256}")
        original_mode = stat.S_IMODE(target_stat.st_mode)
        action = f"replace {target} (mode {original_mode:04o}, SHA-256 {actual_sha256})"

    if not install:
        return f"dry run: would {action}"

    if target_stat is not None:
        backup = target.with_name(target.name + ".backup")
        _write_exclusive(backup, original, original_mode)

        # Ensure the checked target still refers to the same original content
        # before replacing it. The final replacement itself is atomic.
        current_stat, current_contents = inspect_target(target)
        if (
            current_stat is None
            or current_stat.st_dev != target_stat.st_dev
            or current_stat.st_ino != target_stat.st_ino
            or current_contents != original
        ):
            raise InstallError("target changed during installation; original backup was retained")
    else:
        try:
            target.lstat()
        except FileNotFoundError:
            pass
        else:
            raise InstallError("target appeared during installation")

    temporary = target.with_name(f".{target.name}.tmp-{uuid.uuid4().hex}")
    _write_exclusive(temporary, launcher, original_mode)
    try:
        os.replace(temporary, target)
    except OSError:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
    return f"installed launcher: {target} -> {entry.resolve()}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET, help=f"external server file (default: {DEFAULT_TARGET})")
    parser.add_argument("--expected-sha256", help="required hash guard when replacing an existing target")
    parser.add_argument("--install", action="store_true", help="perform the replacement; default behavior only prints the plan")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    try:
        entry = repository_entry(repo_root)
        print(install_launcher(args.target, entry, install=args.install, expected_sha256=args.expected_sha256))
    except (InstallError, OSError) as error:
        print(f"install refused: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
