#!/usr/bin/env python3
"""Run the wiener family of the ImageNet benchmark."""

from pathlib import Path
import sys


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from evaluation.imagenet_benchmark import main

    main(family="wiener")
