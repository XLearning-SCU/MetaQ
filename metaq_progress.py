import sys
from contextlib import nullcontext


def progress_bar(total, *, disabled=False):
    """Keep Unicode progress output out of Windows consoles and batch logs."""
    if disabled or sys.platform == "win32" or not sys.stdout.isatty():
        return nullcontext(lambda: None)

    from alive_progress import alive_bar

    return alive_bar(total, enrich_print=False)
