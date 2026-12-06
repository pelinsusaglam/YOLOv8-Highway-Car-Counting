"""Module entrypoint for ``python -m highway_car_counting``."""

import sys

from highway_car_counting.cli import main

if __name__ == "__main__":
    sys.exit(main())
