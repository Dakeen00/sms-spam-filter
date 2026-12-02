"""Shared start-up code for the scripts: makes `import spamfilter` work
without installing the package, and reads the optional --root argument."""
import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from spamfilter.config import Paths  # noqa: E402


def parse_paths(description, extra_args=None, argv=None):
    """Parse --root (project folder, default: this project) and any extra
    flags. Returns (paths, args)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--root", default=None,
                        help="project folder to read/write (default: this project)")
    for flag, kwargs in (extra_args or []):
        parser.add_argument(flag, **kwargs)
    args = parser.parse_args(argv)
    paths = Paths(args.root) if args.root else Paths()
    return paths, args
