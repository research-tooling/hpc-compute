"""Allow `python -m compute` as well as the `hpc` console script."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
