#!/usr/bin/env python3
"""One cold launch with five samples for each of seeds 101 to 105."""

import sys
from ffn import main

if __name__ == "__main__":
    main(["run", *sys.argv[1:]], fixed=True)
