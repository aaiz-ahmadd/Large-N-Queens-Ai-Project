"""
util.py
-------
Numeric helpers and output formatting shared by the whole project.

Everything in this file is implemented; there are no exercise stubs. The one
that earns its place rather than being generic filler is formatTable, which
lays out the comparison table printed by 'runner.py --compare'.
"""


def clamp(value, low, high):
    """Force 'value' into the closed interval [low, high]."""
    if value < low:
        return low
    if value > high:
        return high
    return value


def mean(values):
    """The arithmetic mean of 'values', or None if there are none."""
    values = list(values)
    if not values:
        return None
    return sum(values) / len(values)


def formatSeconds(seconds):
    """A compact, fixed-ish width rendering of a duration."""
    if seconds is None:
        return '-'
    if seconds < 1e-3:
        return "%.0f us" % (seconds * 1e6)
    if seconds < 1.0:
        return "%.1f ms" % (seconds * 1e3)
    return "%.3f s" % seconds


def formatCount(value):
    """Integers with thousands separators; '-' for None."""
    if value is None:
        return '-'
    return format(int(round(value)), ',d')


def formatTable(headers, rows, aligns=None):
    """
    Lay out a list of rows as an aligned text table.

    'aligns' is a string of 'l'/'r' characters, one per column (default: the
    first column left, the rest right). Returns the list of lines, header and
    separator first, so the caller decides where to print them.
    """
    columns = len(headers)
    cells = []
    for row in rows:
        row = [str(c) for c in row]
        cells.append(row + [''] * (columns - len(row)))
    widths = [len(str(h)) for h in headers]
    for row in cells:
        for i in range(columns):
            widths[i] = max(widths[i], len(row[i]))
    if aligns is None:
        aligns = 'l' + 'r' * (columns - 1)

    def layout(values):
        parts = [values[i].ljust(widths[i]) if aligns[i] == 'l'
                 else values[i].rjust(widths[i]) for i in range(columns)]
        return '  '.join(parts).rstrip()

    total = sum(widths) + 2 * (columns - 1)
    lines = [layout([str(h) for h in headers]), '-' * total]
    lines.extend(layout(row) for row in cells)
    return lines


def downsample(points, limit):
    """
    Thin 'points' down to at most 'limit' entries, keeping the first and the
    last one. Used by the live graph: a long run produces tens of thousands of
    samples and a 280 pixel wide plot cannot show them.
    """
    count = len(points)
    if limit < 2 or count <= limit:
        return list(points)
    step = (count + limit - 1) // limit
    thinned = points[::step]
    if thinned[-1] is not points[-1]:
        thinned.append(points[-1])
    return thinned
