"""
search.py
---------
LARGE N-QUEENS - the algorithms.

Every algorithm here works on the complete-state formulation of problems.py
and returns either a complete list of N rows (state[col] = row) or None if it
gave up. None is a real answer: for N = 2 and N = 3 no solution exists, and a
local search can also simply fail within its step budget.

    greedyInitialState  a start state, not a solver: one pass of
                        column-by-column least-conflicts placement.
    minConflicts        the main algorithm: repair a complete board by
                        repeatedly moving a conflicted queen to its
                        least-conflicting row.  (Course topic: local search on
                        a CSP - min-conflicts is the standard CSP repair
                        heuristic.)
    hillClimbing        steepest-ascent hill climbing with sideways moves and
                        random restarts, for comparison.  (Course topic: hill
                        climbing and its variants, local minima, plateaus.)
    geneticAlgorithm    population-based search: fitness, tournament
                        selection, single-point crossover, mutation, elitism.
                        (Course topic: genetic algorithms on 8-queens.)

WHY THEY ARE FAST ENOUGH TO BE INTERESTING
    All three score a candidate square from three incremental counters instead
    of looking at the board: a queen at (row, col) lies on row 'row', on the
    '\' diagonal 'row - col' and on the '/' diagonal 'row + col', so

        conflicts(col, row) = rows[row] + diagonals[row-col] + anti[row+col]

    is O(1), and moving a queen updates six counters. That turns one
    min-conflicts repair from O(N^2) (recompute the board) into O(N) (score
    the N rows of one column), and _LineCounters below pushes that O(N) down
    to a handful of C-level operations on packed Python integers.

COMPLEXITY SUMMARY (N = board size)
    greedyInitialState  O(N) placements; O(1) expected per placement while a
                        conflict-free row is still easy to hit at random,
                        O(N) per placement in the worst case, so O(N^2)
                        worst case overall.
    minConflicts        O(N) work per repair step (the N rows of one column),
                        O(1) bookkeeping; number of steps is empirical -
                        roughly linear in N in practice, see README.
    hillClimbing        O(N^2) per step: it considers all N*(N-1) moves.
    geneticAlgorithm    O(populationSize * N) per generation.

THE CONTRACT (see problems.py for the full version)
    report() after every placement/move, checkpoint() in loops that do not
    report, problem.rng for all randomness, noteRestart() on restarts,
    countEvaluations(k) for candidate squares examined, setPhase(label) on
    entering a stage. Nothing here is allowed to call board.explicitSolution:
    the formula is the baseline these algorithms are measured against.
"""

from environment import board
from environment.util import IndexedSet
from heuristics import attackingPairsHeuristic

# A line counter is packed into one byte (see _LineCounters). Three of them
# are added together, so a count of 85 or more could overflow its byte and
# carry into its neighbour; the exact-but-slower path is used from then on.
PACK_LIMIT = 85

# How many uniformly random rows greedyInitialState tries before it gives up
# and scans the column exactly.
RANDOM_PROBES = 24

# Finite defaults, so no algorithm can run forever even without a time limit.
DEFAULT_RESTARTS = 100
DEFAULT_GENERATIONS = 1000

# min-conflicts takes one random-walk step once this many iterations in a row
# have left the board unchanged (plus two per attacked queen, because with
# many attacked queens a few idle iterations mean nothing). See minConflicts.
STALL_PATIENCE = 4


# ----------------------------------------------------------------------
# The shared data structure
# ----------------------------------------------------------------------
def _nthOccurrence(buffer, value, index, limit):
    """
    The position of the 'index'-th (0-based) occurrence of the byte 'value' in
    buffer[:limit], assuming there are more than 'index' of them.

    bytes.count/index are C loops, so narrowing the range by halves costs
    about 'limit' scanned bytes in total - much less than counting prefixes
    from 0 every time, and far less than a Python loop over the buffer.
    """
    low, high = 0, limit
    while high - low > 32:
        middle = (low + high) >> 1
        found = buffer.count(value, low, middle)
        if found > index:
            high = middle
        else:
            index -= found
            low = middle
    position = low - 1
    while index >= 0:
        position = buffer.index(value, position + 1, high)
        index -= 1
    return position


class _LineCounters:
    """
    How many queens stand on each row, each '\' diagonal and each '/'
    diagonal, maintained incrementally.

    Two representations of the same three arrays are kept side by side:

      * plain lists (rows, diagonals, antiDiagonals), for O(1) questions such
        as "how many queens attack this one square";
      * the same numbers packed one byte per entry into three Python
        integers, for the one question that is asked once per search step and
        touches the whole column:

            "which rows of column c have the fewest conflicts?"

        The conflict count of every row of column c is
        rows[r] + diagonals[r - c + n - 1] + anti[r + c]; in packed form the
        two diagonal arrays only need shifting into place, because entry i
        sits at byte i, so the whole N-element vector is produced by two
        shifts and two big-integer additions - a few hundred machine words
        instead of N Python iterations. The minimum and a uniformly random
        argmin are then found with bytes.find/count/index, which are C loops.
        Measured at N = 10000: 50 us per query instead of 950 us, i.e. the
        difference between a 10 second and a 1 second run.

    Byte packing is only valid while every single counter stays below
    PACK_LIMIT (85), so that three of them cannot sum past 255 and carry into
    the next byte. 'crowded' counts the entries that broke that bound (85
    queens on one line - possible in principle, never seen in practice) and
    switches the query to the exact list-based path while it is non-zero.
    """

    __slots__ = ('n', 'rows', 'diagonals', 'antiDiagonals', 'rowsPacked',
                 'diagonalsPacked', 'antiDiagonalsPacked', 'mask', 'crowded')

    def __init__(self, n):
        self.n = n
        self.rows = [0] * n
        self.diagonals = [0] * (2 * n - 1)       # key: row - col + n - 1
        self.antiDiagonals = [0] * (2 * n - 1)   # key: row + col
        self.rowsPacked = 0
        self.diagonalsPacked = 0
        self.antiDiagonalsPacked = 0
        self.mask = (1 << (8 * n)) - 1
        self.crowded = 0

    def addAll(self, state):
        """Count every queen of a complete board."""
        add = self.add
        for col, row in enumerate(state):
            if row is not None:
                add(col, row)

    def add(self, col, row):
        """Put a queen on (col, row)."""
        n = self.n
        diagonal = row - col + n - 1
        antiDiagonal = row + col
        rows, diagonals, antiDiagonals = self.rows, self.diagonals, self.antiDiagonals
        rows[row] += 1
        diagonals[diagonal] += 1
        antiDiagonals[antiDiagonal] += 1
        self.rowsPacked += 1 << (8 * row)
        self.diagonalsPacked += 1 << (8 * diagonal)
        self.antiDiagonalsPacked += 1 << (8 * antiDiagonal)
        if rows[row] == PACK_LIMIT:
            self.crowded += 1
        if diagonals[diagonal] == PACK_LIMIT:
            self.crowded += 1
        if antiDiagonals[antiDiagonal] == PACK_LIMIT:
            self.crowded += 1

    def remove(self, col, row):
        """Take the queen off (col, row)."""
        n = self.n
        diagonal = row - col + n - 1
        antiDiagonal = row + col
        rows, diagonals, antiDiagonals = self.rows, self.diagonals, self.antiDiagonals
        rows[row] -= 1
        diagonals[diagonal] -= 1
        antiDiagonals[antiDiagonal] -= 1
        self.rowsPacked -= 1 << (8 * row)
        self.diagonalsPacked -= 1 << (8 * diagonal)
        self.antiDiagonalsPacked -= 1 << (8 * antiDiagonal)
        if rows[row] == PACK_LIMIT - 1:
            self.crowded -= 1
        if diagonals[diagonal] == PACK_LIMIT - 1:
            self.crowded -= 1
        if antiDiagonals[antiDiagonal] == PACK_LIMIT - 1:
            self.crowded -= 1

    def countAt(self, col, row):
        """
        How many queens attack the square (col, row). The queen of column
        'col' itself is not discounted, so either lift it first or only ask
        about rows other than the one it stands on (two squares of the same
        column never share a line, so it cannot interfere).
        """
        n = self.n
        return (self.rows[row] + self.diagonals[row - col + n - 1]
                + self.antiDiagonals[row + col])

    def queenConflicts(self, col, row):
        """How many other queens attack the queen standing on (col, row)."""
        return self.countAt(col, row) - 3

    def isAttacked(self, col, row):
        """True if the queen standing on (col, row) is attacked."""
        n = self.n
        return (self.rows[row] > 1 or self.diagonals[row - col + n - 1] > 1
                or self.antiDiagonals[row + col] > 1)

    def minimumRows(self, col, rng):
        """
        Returns (minimum, row): the smallest number of conflicts any row of
        column 'col' can give a queen, and a UNIFORMLY RANDOM row that
        achieves it. Assumes the queen of 'col' is not currently counted.

        Uniform tie-breaking matters: always taking the first or the lowest
        tied row makes min-conflicts cycle between the same few boards.
        """
        if self.crowded:
            return self._exactMinimumRows(col, rng)
        n = self.n
        vector = ((self.rowsPacked
                   + (self.diagonalsPacked >> (8 * (n - 1 - col)))
                   + (self.antiDiagonalsPacked >> (8 * col))) & self.mask)
        buffer = vector.to_bytes(n, 'little')
        # A conflict-free row is the overwhelmingly common case, and find() is
        # a C scan; only fall back to min() if the first few values are absent.
        position = buffer.find(0)
        if position >= 0:
            minimum = 0
        else:
            minimum = 1
            position = buffer.find(1)
            while position < 0 and minimum < 3:
                minimum += 1
                position = buffer.find(minimum)
            if position < 0:
                minimum = min(buffer)
                position = buffer.find(minimum)
        howMany = buffer.count(minimum)
        if howMany == 1:
            return minimum, position
        return minimum, _nthOccurrence(buffer, minimum, rng.randrange(howMany), n)

    def _exactMinimumRows(self, col, rng):
        """
        The same query without byte packing, used when a line holds 85 or more
        queens. The two diagonal arrays are sliced so that entry i belongs to
        row i, which lets zip() do the whole column in one pass.
        """
        n = self.n
        offset = n - 1 - col
        counts = [r + d + a for r, d, a in zip(
            self.rows, self.diagonals[offset:offset + n],
            self.antiDiagonals[col:col + n])]
        minimum = min(counts)
        best = [row for row, value in enumerate(counts) if value == minimum]
        return minimum, best[rng.randrange(len(best))]


# ----------------------------------------------------------------------
# A start state: greedy column-by-column placement
# ----------------------------------------------------------------------
def greedyInitialState(problem):
    """
    Build a board one column at a time: for every column in turn, put the
    queen on a row with the FEWEST conflicts against the queens already
    placed, breaking ties uniformly at random.

    This is not a solver - it never revisits a column, so it usually finishes
    with a handful of conflicts left for min-conflicts to repair. It is the
    "greedy start" the project compares against the random start.

    HOW THE ROW IS CHOSEN
      1. Try up to RANDOM_PROBES uniformly random rows and take the first one
         that has no conflict at all. Sampling rows uniformly and keeping only
         conflict-free ones is rejection sampling, so the row returned is
         distributed exactly like a uniform choice among the conflict-free
         rows - the same thing the exact scan would produce when the minimum
         is 0.
      2. If none of the probes was clean, scan the column exactly with
         _LineCounters.minimumRows and pick uniformly among the best rows.
    The probes cost O(1) each and succeed while the board is still mostly
    empty; the exact scan is O(N) but is only reached for the later columns,
    where conflict-free rows have become rare or do not exist.

    Returns the complete list. Every queen is reported with placement=True, on
    one single list that is mutated in place, so the GUI can animate the
    construction column by column (the empty columns are None).
    """
    n = problem.n
    problem.setPhase("Greedy placement")
    state = [None] * n
    if n == 1:
        state[0] = 0
        problem.report(state, placement=True)
        problem.countEvaluations(1)
        return state

    counters = _LineCounters(n)
    rows = counters.rows
    diagonals = counters.diagonals
    antiDiagonals = counters.antiDiagonals
    add = counters.add
    minimumRows = counters.minimumRows
    report = problem.report
    randrange = problem.rng.randrange
    probes = min(RANDOM_PROBES, n)
    evaluations = 0

    for col in range(n):
        offset = n - 1 - col
        row = -1
        for probe in range(probes):
            candidate = randrange(n)
            if (rows[candidate] == 0 and diagonals[candidate + offset] == 0
                    and antiDiagonals[candidate + col] == 0):
                row = candidate
                evaluations += probe + 1
                break
        if row < 0:
            evaluations += probes + n
            row = minimumRows(col, problem.rng)[1]
        state[col] = row
        add(col, row)
        report(state, placement=True)

    problem.countEvaluations(evaluations)
    return state


# ----------------------------------------------------------------------
# Min-conflicts
# ----------------------------------------------------------------------
def minConflicts(problem, initialState=None, maxSteps=None):
    """
    MIN-CONFLICTS local search - the project's main algorithm.

        repeat:
            if no queen is attacked: done
            pick a random ATTACKED queen
            move it to the row of its own column with the fewest conflicts
            (ties broken uniformly at random, the current row included)

    Starting board: 'initialState' if given (it is copied, and any empty
    column is filled with a random row so that a hand-made partial board from
    the GUI is a legal start), otherwise problem.getStartState().

    DATA STRUCTURES (all updates O(1) except the row scan)
      * _LineCounters: the row/diagonal counts, which give the conflict count
        of every row of a column in one packed-integer query.
      * conflicted: an IndexedSet of the columns whose queen is attacked, so
        "pick a random conflicted queen" is O(1) and the loop never scans the
        board looking for work.
      * rowSum / diagonalSum / antiDiagonalSum: the SUM of the column indices
        of the queens on each line. This is the trick that keeps the
        conflicted set exact in O(1): after a queen leaves a line that now
        holds exactly one queen, that queen's column is the line's sum, so it
        can be re-examined directly; and when a queen joins a line that now
        holds exactly two, the other one is the sum minus this column. Lines
        that keep two or more queens, or stay empty, cannot change anybody's
        status, so no other column ever has to be touched. Keeping a set of
        columns per line would cost O(N) sets and the same information.

    Plateau moves are allowed on purpose: the current row competes in the
    tie-break, so a queen can stay where it is, and a queen can move to an
    equally bad row. That random sideways wandering is what gets the search
    off plateaus; it is also why the step budget is needed.

    THE ONE ESCAPE HATCH. The rule above can deadlock, and on small boards it
    does. Conflicts are symmetric, so there are always at least two attacked
    queens; if every one of them is ALREADY standing on the best row of its
    own column (its current row is the unique minimum), then no choice the
    rule can make changes anything and the search spins until its budget runs
    out - without the escape below, 3 of 40 seeded runs at N = 8 fail that way
    with either start, and with it none do. So a stall is counted, and once no
    queen has actually moved for STALL_PATIENCE + 2 * (number of attacked
    queens) iterations, the selected queen is sent to a uniformly random row -
    one random-walk step, the standard noise used to escape local minima in
    this family of algorithms. On large boards the counter effectively never
    fires (there are far too many attacked queens for all of them to be
    locally optimal): at N = 5000 the move and evaluation counts are identical
    whether the escape is enabled or not.

    STOPPING: a solution (return the state), the step budget
    (100*N + 1000 by default -> return None), or SearchTimeout/SearchStopped
    raised by checkpoint()/report().
    """
    n = problem.n
    if n in (2, 3):
        return None
    problem.setPhase("Min-conflicts repair")
    rng = problem.rng

    if initialState is None:
        state = problem.getStartState()
    else:
        # normalizeState also protects the line counters from a board of the
        # wrong length or with rows that do not exist on this board.
        state = board.normalizeState(initialState, n)
        randrange = rng.randrange
        for col in range(n):
            if state[col] is None:
                state[col] = randrange(n)
    if maxSteps is None:
        maxSteps = 100 * n + 1000

    counters = _LineCounters(n)
    counters.addAll(state)
    rows = counters.rows
    diagonals = counters.diagonals
    antiDiagonals = counters.antiDiagonals

    # The sum of the columns of the queens on each line (see docstring).
    rowSum = [0] * n
    diagonalSum = [0] * (2 * n - 1)
    antiDiagonalSum = [0] * (2 * n - 1)
    for col, row in enumerate(state):
        rowSum[row] += col
        diagonalSum[row - col + n - 1] += col
        antiDiagonalSum[row + col] += col

    conflicted = IndexedSet(col for col, row in enumerate(state)
                            if rows[row] > 1 or diagonals[row - col + n - 1] > 1
                            or antiDiagonals[row + col] > 1)
    columns = conflicted.items
    addConflicted = conflicted.add
    dropConflicted = conflicted.discard
    addQueen = counters.add
    removeQueen = counters.remove
    minimumRows = counters.minimumRows
    report = problem.report
    checkpoint = problem.checkpoint
    countEvaluations = problem.countEvaluations
    randrange = rng.randrange

    def refresh(other):
        """Recompute whether the queen of column 'other' is still attacked."""
        row = state[other]
        if (rows[row] > 1 or diagonals[row - other + n - 1] > 1
                or antiDiagonals[row + other] > 1):
            addConflicted(other)
        else:
            dropConflicted(other)

    stalled = 0
    for step in range(maxSteps):
        checkpoint()
        if not columns:
            return state
        col = columns[randrange(len(columns))]
        oldRow = state[col]

        # Lift the queen off the board ---------------------------------
        removeQueen(col, oldRow)
        dropConflicted(col)
        diagonal = oldRow - col + n - 1
        antiDiagonal = oldRow + col
        rowSum[oldRow] -= col
        diagonalSum[diagonal] -= col
        antiDiagonalSum[antiDiagonal] -= col
        # A line left with a single queen may have just freed that queen.
        if rows[oldRow] == 1:
            refresh(rowSum[oldRow])
        if diagonals[diagonal] == 1:
            refresh(diagonalSum[diagonal])
        if antiDiagonals[antiDiagonal] == 1:
            refresh(antiDiagonalSum[antiDiagonal])

        # Choose the least-conflicting row of this column ---------------
        if stalled > STALL_PATIENCE + 2 * len(columns):
            # Every attacked queen is already standing on the best row of its
            # own column, so the rule above cannot move anything: take one
            # random-walk step to break the deadlock (see docstring).
            newRow = randrange(n - 1)
            if newRow >= oldRow:
                newRow += 1
            minimum = counters.countAt(col, newRow)
            countEvaluations(1)
            stalled = 0
        else:
            minimum, newRow = minimumRows(col, rng)
            countEvaluations(n)

        # Put it back --------------------------------------------------
        addQueen(col, newRow)
        diagonal = newRow - col + n - 1
        antiDiagonal = newRow + col
        rowSum[newRow] += col
        diagonalSum[diagonal] += col
        antiDiagonalSum[antiDiagonal] += col
        # A line that now holds exactly two queens has just trapped the other.
        if rows[newRow] == 2:
            addConflicted(rowSum[newRow] - col)
        if diagonals[diagonal] == 2:
            addConflicted(diagonalSum[diagonal] - col)
        if antiDiagonals[antiDiagonal] == 2:
            addConflicted(antiDiagonalSum[antiDiagonal] - col)
        if minimum:
            addConflicted(col)

        if newRow != oldRow:
            stalled = 0
            state[col] = newRow
            report(state)
        else:
            stalled += 1

    return None


# ----------------------------------------------------------------------
# Hill climbing
# ----------------------------------------------------------------------
def hillClimbing(problem, sidewaysLimit=100, maxRestarts=None):
    """
    STEEPEST-ASCENT HILL CLIMBING on the complete-state formulation, with
    sideways moves and random restarts.

        each step: look at ALL N*(N-1) single-queen moves, take one of the
        best (ties uniformly at random)
            improving move  -> take it
            no improving move, but an equally good one and fewer than
            'sidewaysLimit' sideways moves in a row -> take it (plateau walk)
            otherwise       -> the board is a local minimum: restart from a
                               fresh random board (problem.noteRestart())

    Each candidate move is scored in O(1) from the line counters:
        delta = conflicts(col, newRow) - conflicts(col, currentRow)
    so a step is O(N^2) and the number of attacking pairs is maintained
    incrementally instead of being recomputed.

    PRACTICAL ONLY FOR SMALL AND MEDIUM N, for three separate reasons:
      * O(N^2) per step (N = 1000 means a million candidates per single
        queen move, and thousands of steps are needed);
      * local minima: steepest ascent commits to the best move, so it walks
        into configurations where every single-queen move makes things worse
        and only a restart helps - and a restart throws away all progress;
      * plateaus: large boards have enormous plateaus of equal cost, and the
        sideways allowance is the only way across them.
    min-conflicts avoids all three by only ever looking at one column (O(N)
    per step) and by accepting its best row even when that is not the best
    move on the board. The comparison in the README caps hill climbing at
    N = 128 for exactly this reason.

    STOPPING: a solution, 'maxRestarts' exhausted (DEFAULT_RESTARTS), the
    per-restart step budget, or the time limit.
    """
    n = problem.n
    if n in (2, 3):
        return None
    problem.setPhase("Hill climbing")
    rng = problem.rng
    if maxRestarts is None:
        maxRestarts = DEFAULT_RESTARTS
    # Improving moves are bounded (every one lowers an integer cost that
    # cannot go below 0) and sideways runs are bounded, but the product can
    # still be large, so each attempt also gets an explicit step budget.
    stepLimit = 20 * n + 20 * (sidewaysLimit + 1)
    randrange = rng.randrange
    report = problem.report
    checkpoint = problem.checkpoint
    sentinel = 3 * n + 1          # larger than any possible conflict count

    state = problem.getStartState()
    for attempt in range(maxRestarts + 1):
        if attempt:
            problem.noteRestart()
            state = problem.randomState()
        counters = _LineCounters(n)
        counters.addAll(state)
        rows = counters.rows
        diagonals = counters.diagonals
        antiDiagonals = counters.antiDiagonals
        total = problem.value(state)
        sideways = 0

        for step in range(stepLimit):
            if total == 0:
                return state
            checkpoint()
            bestDelta = None
            bestCol = bestRow = -1
            ties = 0
            for col in range(n):
                row = state[col]
                offset = n - 1 - col
                # The conflict count of every row of this column, in one pass.
                # The queen's own row is masked out: it is not a move.
                counts = [r + d + a for r, d, a in zip(
                    rows, diagonals[offset:offset + n],
                    antiDiagonals[col:col + n])]
                current = counts[row] - 3
                counts[row] = sentinel
                minimum = min(counts)
                delta = minimum - current
                if bestDelta is None or delta < bestDelta:
                    bestDelta = delta
                    ties = counts.count(minimum)
                    bestCol = col
                    bestRow = counts.index(minimum) if ties == 1 else -1
                elif delta == bestDelta:
                    found = counts.count(minimum)
                    ties += found
                    # Weighted reservoir sampling: this column wins with
                    # probability (its ties) / (all ties seen so far), which
                    # leaves every tied move equally likely overall.
                    if randrange(ties) < found:
                        bestCol = col
                        bestRow = -1
                if bestCol == col and bestRow < 0:
                    best = [r for r, value in enumerate(counts) if value == minimum]
                    bestRow = best[randrange(len(best))]
            problem.countEvaluations(n * (n - 1))

            if bestDelta < 0:
                sideways = 0
            elif bestDelta == 0 and sideways < sidewaysLimit:
                sideways += 1
            else:
                break        # local minimum or plateau exhausted: restart

            counters.remove(bestCol, state[bestCol])
            counters.add(bestCol, bestRow)
            state[bestCol] = bestRow
            total += bestDelta
            report(state)

    return None


# ----------------------------------------------------------------------
# Genetic algorithm
# ----------------------------------------------------------------------
def geneticAlgorithm(problem, populationSize=100, maxGenerations=None,
                     mutationRate=0.05, tournamentSize=3, elitism=2):
    """
    A GENETIC ALGORITHM over complete boards - the 8-queens example from the
    course, implemented for any N.

        individual  a complete board (a list of N rows), i.e. exactly the
                    state representation, so no encoding/decoding is needed
        fitness     N(N-1)/2 - attackingPairs(individual), maximal (and equal
                    to N(N-1)/2) exactly on a solution
        selection   tournament of 'tournamentSize' random individuals
        crossover   single point: child = parentA[:cut] + parentB[cut:]
        mutation    every gene independently, with probability 'mutationRate',
                    jumps to a random row
        elitism     the best 'elitism' individuals survive unchanged, so the
                    best fitness can never get worse

    The best individual of every generation is reported (a copy, because the
    population is replaced wholesale), so the GUI shows generation-by-
    generation progress rather than single queen moves; 'moves' in the
    statistics is therefore the number of generations for this algorithm.

    PRACTICAL FOR SMALL N ONLY. Each generation costs
    O(populationSize * N) just to evaluate, crossover mixes two boards whose
    good structure is global (a cut usually breaks the diagonals on both
    sides), and the number of generations needed grows quickly: the
    comparison caps it at N = 64. It is included because it is the course's
    second local-search technique and because the contrast with min-conflicts
    is the point - a population of 100 boards costs 100 evaluations per
    generation to make one step, while min-conflicts makes a step per column
    scan.

    STOPPING: maximal fitness, 'maxGenerations' (DEFAULT_GENERATIONS), or the
    time limit.
    """
    n = problem.n
    if n in (2, 3):
        return None
    problem.setPhase("Genetic algorithm")
    rng = problem.rng
    if maxGenerations is None:
        maxGenerations = DEFAULT_GENERATIONS
    if n == 1:
        state = [0]
        problem.report(state, placement=True)
        problem.countEvaluations(1)
        return state

    elitism = max(0, min(elitism, populationSize))
    maximumFitness = n * (n - 1) // 2
    # The one place an algorithm scores a whole board outside problem.value():
    # the objective comes from heuristics.py rather than being inlined here.
    attackingPairs = attackingPairsHeuristic
    random = rng.random
    randrange = rng.randrange

    population = [problem.randomState() for _ in range(populationSize)]
    fitness = [maximumFitness - attackingPairs(individual) for individual in population]
    problem.countEvaluations(populationSize)

    def tournament():
        """The fittest of 'tournamentSize' uniformly random individuals."""
        winner = randrange(populationSize)
        for _ in range(tournamentSize - 1):
            challenger = randrange(populationSize)
            if fitness[challenger] > fitness[winner]:
                winner = challenger
        return population[winner]

    for generation in range(maxGenerations):
        problem.checkpoint()
        order = sorted(range(populationSize), key=fitness.__getitem__, reverse=True)
        best = order[0]
        problem.report(list(population[best]))
        if fitness[best] == maximumFitness:
            return list(population[best])

        children = [list(population[i]) for i in order[:elitism]]
        while len(children) < populationSize:
            parentA = tournament()
            parentB = tournament()
            cut = randrange(1, n)
            child = parentA[:cut] + parentB[cut:]
            for gene in range(n):
                if random() < mutationRate:
                    child[gene] = randrange(n)
            children.append(child)
        population = children
        fitness = [maximumFitness - attackingPairs(individual) for individual in population]
        problem.countEvaluations(populationSize)

    return None
