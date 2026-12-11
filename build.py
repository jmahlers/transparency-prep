#!/usr/bin/env python3
"""
build.py - package transparency_prep.py as a standalone application

    python build.py                 build for whatever platform you are on
    python build.py --slim          leave numpy out (much smaller, no 16-bit)
    python build.py --onedir        folder instead of one file; starts faster
    python build.py --icon app.ico  use a custom icon

PyInstaller cannot cross-compile.  Run this on Windows to get a .exe, on macOS
to get a .app.  If you have no Windows machine, use the GitHub Actions workflow
in .github/workflows/build-windows.yml instead - it builds the .exe on a Windows runner.
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

APP_NAME = "TransparencyPrep"
HERE = Path(__file__).resolve().parent
IS_WINDOWS = os.name == "nt"
IS_MAC = sys.platform == "darwin"

# Trimmed out to keep the download small.  None of these are imported by the
# app; they just tend to be sitting in the same environment.
EXCLUDES = ["matplotlib", "scipy", "pandas", "IPython", "notebook", "pytest",
            "PyQt5", "PyQt6", "PySide2", "PySide6", "tornado", "jedi",
            "sphinx", "setuptools._distutils"]


def say(msg=""):
    print(msg, flush=True)


def run(cmd, **kw):
    say("  $ " + " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, check=True, **kw)


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def dir_size(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def check_environment(slim):
    """Make sure the pieces we need are present before spending build time."""
    problems = []

    if sys.version_info < (3, 8):
        problems.append(f"Python {sys.version_info.major}.{sys.version_info.minor} "
                        "is too old; use 3.8 or newer.")

    try:
        import tkinter  # noqa: F401
    except ImportError:
        if IS_MAC:
            problems.append("tkinter is missing.  The python.org installer includes "
                            "it; Homebrew python needs `brew install python-tk`.")
        elif IS_WINDOWS:
            problems.append("tkinter is missing.  Re-run the Python installer and "
                            "tick 'tcl/tk and IDLE'.")
        else:
            problems.append("tkinter is missing.  Try `sudo apt install python3-tk`.")

    try:
        import PIL  # noqa: F401
    except ImportError:
        say("Pillow is not installed; installing it now.")
        try:
            run([sys.executable, "-m", "pip", "install", "Pillow"])
        except subprocess.CalledProcessError:
            problems.append("Could not install Pillow.  Run: pip install Pillow")

    if not slim:
        try:
            import numpy  # noqa: F401
        except ImportError:
            say("numpy is not installed, so the build will not support 16-bit "
                "files.  Install it, or pass --slim to silence this.")

    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        say("PyInstaller is not installed; installing it now.")
        try:
            run([sys.executable, "-m", "pip", "install", "pyinstaller"])
        except subprocess.CalledProcessError:
            problems.append("Could not install PyInstaller.  Run: pip install pyinstaller")

    return problems


def build(script, args):
    work = HERE / "build"
    dist = HERE / "dist"
    for path in (work, dist):
        if path.exists():
            shutil.rmtree(path)

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--name", APP_NAME,
        "--onedir" if args.onedir else "--onefile",
        "--windowed",                      # no console window behind the GUI
        "--noconfirm",
        "--clean",
        "--noupx",                         # UPX packing trips antivirus scanners
        "--distpath", str(dist),
        "--workpath", str(work),
        "--specpath", str(work),
        # Pillow finds tkinter through this shim; PyInstaller misses it otherwise
        # and the image previews fail at runtime instead of at build time.
        "--hidden-import", "PIL._tkinter_finder",
    ]

    excludes = list(EXCLUDES)
    if args.slim:
        excludes.append("numpy")
    for mod in excludes:
        cmd += ["--exclude-module", mod]

    if args.icon:
        icon = Path(args.icon).resolve()
        if not icon.exists():
            sys.exit(f"Icon not found: {icon}")
        cmd += ["--icon", str(icon)]

    cmd.append(str(script))
    run(cmd)
    return dist


def package(dist, args):
    """Return (path to hand over, note about it)."""
    if IS_MAC:
        app = dist / f"{APP_NAME}.app"
        if app.exists():
            archive = dist / f"{APP_NAME}-mac.zip"
            # ditto preserves the bundle's symlinks and permissions; plain zip
            # can produce a .app that macOS refuses to open.
            run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent",
                 str(app), str(archive)])
            return archive, "unzip, then drag to Applications"
        return dist / APP_NAME, "command-line binary"

    if IS_WINDOWS and not args.onedir:
        return dist / f"{APP_NAME}.exe", "double-click to run"

    if args.onedir:
        folder = dist / APP_NAME
        archive = dist / f"{APP_NAME}-{platform.system().lower()}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for f in folder.rglob("*"):
                if f.is_file():
                    z.write(f, f.relative_to(folder.parent))
        return archive, f"unzip, then run {APP_NAME}"

    return dist / APP_NAME, "run it directly"


def main():
    ap = argparse.ArgumentParser(description="Package Transparency Prep")
    ap.add_argument("--script", default=str(HERE / "transparency_prep.py"),
                    help="path to transparency_prep.py")
    ap.add_argument("--slim", action="store_true",
                    help="leave numpy out: much smaller, drops 16-bit support")
    ap.add_argument("--onedir", action="store_true",
                    help="build a folder instead of one file; starts faster")
    ap.add_argument("--icon", help=".ico on Windows, .icns on macOS")
    args = ap.parse_args()

    script = Path(args.script).resolve()
    if not script.exists():
        sys.exit(f"Cannot find {script}\nPut build.py next to transparency_prep.py, "
                 f"or pass --script /path/to/transparency_prep.py")

    say(f"{APP_NAME} build")
    say(f"  platform  {platform.system()} {platform.machine()}")
    say(f"  python    {platform.python_version()}")
    say(f"  source    {script.name}")
    say()

    if not IS_WINDOWS:
        say("Note: this machine will produce a "
            f"{'macOS .app' if IS_MAC else platform.system()} build, not a Windows .exe.")
        say("      PyInstaller cannot cross-compile.  For a .exe, either run this")
        say("      script on Windows or use the GitHub Actions workflow.")
        say()

    problems = check_environment(args.slim)
    if problems:
        say("Cannot build yet:")
        for p in problems:
            say(f"  - {p}")
        sys.exit(1)

    say("Building.  This takes a minute or two.")
    say()
    try:
        dist = build(script, args)
    except subprocess.CalledProcessError as exc:
        sys.exit(f"\nPyInstaller failed (exit {exc.returncode}).  The output above "
                 f"says why.")

    target, note = package(dist, args)
    if not target.exists():
        sys.exit(f"\nBuild finished but {target.name} is missing.  Look in {dist}.")

    size = dir_size(target) if target.is_dir() else target.stat().st_size
    say()
    say("Done.")
    say(f"  {target}")
    say(f"  {human(size)} \u2014 {note}")
    say()

    if size > 20 * 1024 * 1024:
        say("Too big for most email attachments.  Send a download link, or")
        say("rebuild with --slim to drop numpy and roughly halve it.")
        say()

    if IS_WINDOWS:
        say("On the recipient's machine Windows will show 'Windows protected your")
        say("PC' because the file is unsigned.  They click More info, then Run")
        say("anyway.  Worth warning them, or it looks like a virus.")
    elif IS_MAC:
        say("On the recipient's Mac, Gatekeeper will refuse an unsigned app on")
        say("first launch.  They right-click the app and choose Open, which gives")
        say("them an Open button the normal double-click does not.")


if __name__ == "__main__":
    main()
