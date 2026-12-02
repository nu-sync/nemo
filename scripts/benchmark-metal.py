#!/usr/bin/env python3
"""Run the same-device Metal reference under the frontier deadline."""
import os
from pathlib import Path
import sys

from frontier_budget import supervise_script


def main():
    source = Path(__file__).with_name("metal-reference-bench.swift")
    os.execvp("xcrun", ["xcrun", "swift", "-O", str(source), *sys.argv[1:]])


if __name__ == "__main__":
    supervise_script()
    main()
