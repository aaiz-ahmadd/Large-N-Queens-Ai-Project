"""
util.py
-------
Containers, numeric helpers and output formatting shared by the whole project.

Everything in this file is implemented; there are no exercise stubs. Two of
these earn their place rather than being generic filler:

  * IndexedSet - a set that can also return a uniformly random member in O(1).
    min-conflicts has to do exactly that ("pick a random conflicted column")
    once per iteration, and random.choice needs an indexable sequence.
  * formatTable - the table printed by 'runner.py --compare'.
"""


class IndexedSet:
    """
    An unordered collection of hashable items with O(1) add, discard,
    membership test and uniformly random choice.

    A plain set cannot do random choice in O(1) (random.sample(s, 1) walks the
    hash table), so the items are also kept in a list and 'index' remembers
    where each item sits. discard() fills the hole with the last item, which
    makes the iteration order arbitrary - nothing here depends on it.
    """

    def __init__(self, items=()):
        self.items = []
        self.index = {}
        for item in items:
            self.add(item)

    def add(self, item):
        """Add 'item'. Returns True if it was not already there."""
        if item in self.index:
            return False
        self.index[item] = len(self.items)
        self.items.append(item)
        return True

    def discard(self, item):
        """Remove 'item' if present. Returns True if something was removed."""
        position = self.index.pop(item, None)
        if position is None:
            return False
        last = self.items.pop()
        if position < len(self.items):
            self.items[position] = last
            self.index[last] = position
        return True

    def randomChoice(self, rng):
        """A uniformly random member. Raises IndexError when empty."""
        return self.items[rng.randrange(len(self.items))]

    def clear(self):
        self.items = []
        self.index = {}

    def __contains__(self, item):
        return item in self.index

    def __iter__(self):
        return iter(self.items)

    def __len__(self):
        return len(self.items)

    def __repr__(self):
        return "IndexedSet(%r)" % (self.items,)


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
