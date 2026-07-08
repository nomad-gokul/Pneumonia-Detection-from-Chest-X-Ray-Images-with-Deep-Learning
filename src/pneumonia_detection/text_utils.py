"""Small text / timestamp helper utilities ported from the notebook."""

import datetime
import re


def date_time(x):
    """Return a formatted timestamp string for the given format code ``x``.

    ==  ================================================
    x   result
    ==  ================================================
    1   ``Timestamp: YYYY-mm-dd HH:MM:SS``
    2   ``Timestamp: YYYY-Mon-dd HH:MM:SS``
    3   ``Date now: <full datetime>``
    4   ``Date today: <date>``
    ==  ================================================

    Any other value returns ``None`` (matching the notebook).
    """
    if x == 1:
        return "Timestamp: {:%Y-%m-%d %H:%M:%S}".format(datetime.datetime.now())
    if x == 2:
        return "Timestamp: {:%Y-%b-%d %H:%M:%S}".format(datetime.datetime.now())
    if x == 3:
        return "Date now: %s" % datetime.datetime.now()
    if x == 4:
        return "Date today: %s" % datetime.date.today()
    return None


def debug(x):
    """Print ``x`` surrounded by dashes (debugging helper from the notebook)."""
    print("-" * 40, x, "-" * 40)


def name_correct(name):
    """Title-case ``name`` after replacing non-alphabetic characters.

    Everything except ASCII letters and the ``,`` and ``:`` characters is
    replaced with a space, then the result is title-cased.
    """
    return re.sub(r"[^a-zA-Z,:]", " ", name).title()
