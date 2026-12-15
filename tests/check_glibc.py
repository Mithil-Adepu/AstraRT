"""Fail the release job when an extension needs glibc newer than Ubuntu 24.04."""

import re
import sys
from zipfile import ZipFile

with ZipFile(sys.argv[1]) as wheel:
    modules = [name for name in wheel.namelist() if name.endswith(".so")]
    if len(modules) != 2:
        raise SystemExit("expected two compiled extensions")
    for name in modules:
        versions = re.findall(rb"GLIBC_(\d+)\.(\d+)", wheel.read(name))
        newest = max((int(major), int(minor)) for major, minor in versions)
        print(name, newest)
        if newest > (2, 39):
            raise SystemExit("wheel requires glibc newer than 2.39")
