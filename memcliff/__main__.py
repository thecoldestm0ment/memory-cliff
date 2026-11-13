"""`python -m memcliff <command>`: see memcliff/cli.py and docs/runbook.md."""
import sys

from memcliff.cli import main

raise SystemExit(main(sys.argv[1:]))
