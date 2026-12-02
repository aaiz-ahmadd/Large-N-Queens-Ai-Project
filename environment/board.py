"""
board.py
--------
The N-Queens state representation and everything you can ask about a board.

STATE
    A list (or tuple) with

        state[col] = the row of the queen standing in column 'col'

    0-indexed, row 0 at the top. One queen per column is therefore built into
    the representation: the "same column" constraint can never be violated and
    the search space is n^n instead of C(n*n, n).

    PARTIAL states are allowed, because the greedy start builds a board one
    column at a time and the GUI lets you place single queens by hand:
      * state[col] may be None, meaning "column col is still empty";
      * the sequence may also be shorter than n, meaning the columns from
        len(state) on are empty.

ATTACKS
    Two queens attack each other when they share a row (r1 == r2) or a
    diagonal (|r1 - r2| == |c1 - c2|). Three families of lines therefore
    matter, and a queen at (row, col) is identified on them by

        row            the row
        row - col      the '\' diagonal
        row + col      the '/' diagonal

    All the scoring below is a single O(N) pass that counts how many queens
    sit on each of those lines: a line holding k queens contributes k(k-1)/2
    attacking pairs. The naive "compare every pair" alternative is O(N^2) and
    is unusable at the sizes this project targets.
"""

import operator
import random as _random
from collections import Counter


def _lineCounts(state):
    """
    Returns (rows, diagonals, antiDiagonals): three Counters mapping a line
    key to the number of queens on that line. Empty columns are ignored.
    """
    if None not in state:
        # Fast path for complete boards (the usual case during local search):
        # Counter(iterable) and map() do the whole pass in C.
        columns = range(len(state))
        return (Counter(state),
                Counter(map(operator.sub, state, columns)),
                Counter(map(operator.add, state, columns)))
    rows = Counter()
    diagonals = Counter()
    antiDiagonals = Counter()
    for col, row in enumerate(state):
        if row is None:
            continue
        rows[row] += 1
        diagonals[row - col] += 1
        antiDiagonals[row + col] += 1
    return rows, diagonals, antiDiagonals


def attackingPairs(state):
    """
    The number of attacking pairs of queens on 'state' - the objective the
    local searches minimise. 0 means "solved". Empty columns are ignored, so
    this is also the natural score of a partial board. O(N).
    """
    total = 0
    for counts in _lineCounts(state):
        for queensOnLine in counts.values():
            if queensOnLine > 1:
                total += queensOnLine * (queensOnLine - 1) // 2
    return total


def attackedColumns(state):
    """
    The set of columns whose queen is attacked by at least one other queen.
    The GUI paints those queens red and the rest green. O(N).
    """
    rows, diagonals, antiDiagonals = _lineCounts(state)
    attacked = set()
    for col, row in enumerate(state):
        if row is None:
            continue
        if (rows[row] > 1 or diagonals[row - col] > 1
                or antiDiagonals[row + col] > 1):
            attacked.add(col)
    return attacked


def conflictsAt(state, col, row):
    """
    How many OTHER queens would attack a queen placed on (col, row). The queen
    currently standing in column 'col' is ignored, so this answers "how good
    would this move be" as well as "how bad is the current square".

    This is the naive O(N) definition. The algorithms use the LineCounter in
    search.py instead, which answers the same question with three look-ups;
    tests.py uses this function as the slow-but-obvious reference.
    """
    count = 0
    for otherCol, otherRow in enumerate(state):
        if otherRow is None or otherCol == col:
            continue
        if otherRow == row or abs(otherRow - row) == abs(otherCol - col):
            count += 1
    return count


def isSafe(state, col, row):
    """True when no other queen attacks the square (col, row)."""
    return conflictsAt(state, col, row) == 0


def isSolution(state, n):
    """
    True only for a *complete and valid* solution: n columns, every row an
    integer in [0, n) and not a single attacking pair. Every algorithm's
    answer is pushed through this before it is believed.
    """
    if state is None or len(state) != n:
        return False
    for row in state:
        if row is None or not isinstance(row, int) or not 0 <= row < n:
            return False
    return attackingPairs(state) == 0


def placedCount(state):
    """The number of queens actually on the board."""
    return sum(1 for row in state if row is not None)


def normalizeState(state, n):
    """
    Force a board that came from outside into the canonical shape: a list of
    exactly n entries, each either None (an empty column) or a row in [0, n).

    Columns beyond n are dropped, missing columns are added as empty, and an
    entry that is not a legal row for this board (out of range, or not a whole
    number) becomes an empty column. Everything that accepts a caller-supplied
    board - problem 'initial' boards, min-conflicts' 'initialState' - goes
    through this first, because the LineCounter in search.py indexes straight
    into fixed-size lists and would be corrupted by a stray value.
    """
    if state is None:
        return [None] * n
    rows = list(state[:n])
    if len(rows) < n:
        rows.extend([None] * (n - len(rows)))
    for col, row in enumerate(rows):
        if row is None:
            continue
        if not isinstance(row, int) or isinstance(row, bool) or not 0 <= row < n:
            rows[col] = None
    return rows


def randomState(n, rng=None, permutation=False):
    """
    A complete random board.

    permutation=False (default) draws every row independently, so rows repeat
    and the board usually starts with O(N) row conflicts. permutation=True
    draws a random permutation instead: no two queens share a row, only the
    diagonals can be wrong. The default is the honest "random start" the
    experiments compare against the greedy start.
    """
    if rng is None:
        rng = _random.Random()
    if permutation:
        rows = list(range(n))
        rng.shuffle(rows)
        return rows
    randrange = rng.randrange
    return [randrange(n) for _ in range(n)]


def explicitSolution(n):
    """
    A solution built by a closed-form rule instead of by searching - the
    standard construction that exists for every n except 2 and 3.

    This is NOT a search and no algorithm in search.py is allowed to call it.
    It is here for two honest uses:
      * a trusted oracle: tests.py checks it really is a solution for sizes up
        to 100003, which also validates isSolution/attackingPairs;
      * the 'known' baseline in the GUI and in the comparison table, so the
        cost of searching can be read against the cost of simply knowing.

    The rule (1-indexed, converted to 0-indexed at the end): list the even
    numbers, then the odd numbers, with two special cases.

    Returns None for n = 2 and n = 3, where no solution exists.
    """
    if n <= 0:
        return []
    if n == 1:
        return [0]
    if n in (2, 3):
        return None
    evens = list(range(2, n + 1, 2))
    odds = list(range(1, n + 1, 2))
    remainder = n % 6
    if remainder == 2:
        # swap the first two odd numbers and send 5 to the back
        if len(odds) >= 2:
            odds[0], odds[1] = odds[1], odds[0]
        if 5 in odds:
            odds.remove(5)
            odds.append(5)
    elif remainder == 3:
        # move 2 to the end of the evens, and 1 and 3 to the end of the odds
        if 2 in evens:
            evens.remove(2)
            evens.append(2)
        for value in (1, 3):
            if value in odds:
                odds.remove(value)
                odds.append(value)
    return [value - 1 for value in evens + odds]


def toText(state, n):
    """
    The board as text, one line per row, intended for small n (the CLI only
    offers it up to n = 60):

        Q  a queen that nothing attacks
        X  a queen that is attacked
        .  an empty square

    'state' may be partial; empty columns simply show no queen at all.
    """
    attacked = attackedColumns(state)
    grid = [['.'] * n for _ in range(n)]
    for col, row in enumerate(state):
        if row is None or not 0 <= row < n or col >= n:
            continue
        grid[row][col] = 'X' if col in attacked else 'Q'
    return '\n'.join(' '.join(row) for row in grid)
