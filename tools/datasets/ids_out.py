#!/usr/bin/env python3
"""One place to open an `--ids-out` list, so a rerun cannot silently lose one.

A rerun that points `--ids-out` at a list that somebody else made
succeeds, and the damage shows only later, by eye. Two tracked ids files
were lost this way.

A converter calls `open_ids_out(path, force)` instead of `open(path, "w")`
and adds `--force-ids-out` beside its `--ids-out`.
"""

import os


def open_ids_out(path, force=False):
    """Open `path` for writing, refusing to overwrite a file already there.

    Refuses with SystemExit BEFORE opening, so the file on disk is untouched.
    Opening with "w" first and checking afterwards would truncate the very
    thing this protects.
    """
    if os.path.exists(path) and not force:
        raise SystemExit(
            "refusing to overwrite the ids list at %s\n"
            "Something already wrote that file. Two tracked lists were lost "
            "this way.\n"
            "Write somewhere else, or pass --force-ids-out to overwrite it "
            "on purpose." % path)
    return open(path, "w")
