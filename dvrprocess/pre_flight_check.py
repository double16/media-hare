#!/usr/bin/env python3
import sys

import common
from common import proc_invoker


def main():
    common.setup_cli()
    if proc_invoker.pre_flight_check():
        return 0
    return 255


if __name__ == "__main__":
    sys.exit(main())
