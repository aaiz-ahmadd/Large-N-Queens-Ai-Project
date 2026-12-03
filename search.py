"""
search.py
---------
LARGE N-QUEENS - the algorithms, written to be read.

Every algorithm receives a problem (see environment/problems.py) and returns a
complete board - a list of N rows, state[col] = row - or None if it gave up.
None is a real answer: N = 2 and N = 3 have no solution, and a local search can
also run out of steps.

    greedyInitialization      builds a start board: column by column, put each
                              queen on the row with the fewest conflicts so far.
    minConflictsSearch        the main algorithm: repeatedly move one attacked
                              queen to the least-conflicting row of its column.
    hillClimbingSearch        steepest-ascent hill climbing with sideways moves
                              and random restarts.
    geneticAlgorithmSearch    a population of boards: selection, crossover,
                              mutation, elitism.

Conventions (the same idea as the maze project's search.py):
  * problem.report(state)   after every move (the GUI animates these)
  * problem.checkpoint()    once per loop iteration (time limit / Stop button)
  * problem.rng             for ALL randomness, so a run repeats from its seed
  * problem.countEvaluations(k) for the squares you scored
  * problem.setPhase(label) / problem.noteRestart() for the status panel
"""

from environment import board
from heuristics import attackingPairsHeuristic

DEFAULT_RESTARTS = 100
DEFAULT_GENERATIONS = 1000


# ----------------------------------------------------------------------
# The one helper all three local searches share
# ----------------------------------------------------------------------
class LineCounter:
    """
    How many queens stand on each row, each '\\' diagonal and each '/' diagonal.

    A queen on (col, row) lies on row 'row', on diagonal row - col and on
    anti-diagonal row + col. So the number of queens attacking a square is just
    three look-ups, instead of a loop over the whole board:

        attackers(col, row) = rows[row] + diagonals[row - col] + antiDiagonals[row + col]

    (the diagonal index is shifted by n - 1 so it is never negative).
    Moving a queen is one remove() and one add(), both O(1).
    """

    def __init__(self, n, state=()):
        self.n = n
        self.rows = [0] * n
        self.diagonals = [0] * (2 * n - 1)
        self.antiDiagonals = [0] * (2 * n - 1)
        for col, row in enumerate(state):
            if row is not None:
                self.add(col, row)

    def add(self, col, row):
        self.rows[row] += 1
        self.diagonals[row - col + self.n - 1] += 1
        self.antiDiagonals[row + col] += 1

    def remove(self, col, row):
        self.rows[row] -= 1
        self.diagonals[row - col + self.n - 1] -= 1
        self.antiDiagonals[row + col] -= 1

    def attackers(self, col, row):
        """Queens on the three lines through (col, row)."""
        return (self.rows[row] + self.diagonals[row - col + self.n - 1]
                + self.antiDiagonals[row + col])

    def isAttacked(self, col, row):
        """Is the queen standing on (col, row) attacked? (It counts itself 3 times.)"""
        return self.attackers(col, row) > 3

    def scoreColumn(self, col):
        """
        attackers() of EVERY row of column 'col', as a list indexed by row.
        Row r of this column sits on diagonal slot r + (n - 1 - col) and
        anti-diagonal slot r + col, so two slices line the three arrays up.
        Note: if the column's queen is still on the board it counts itself 3
        times on its own row - lift it first, or correct for it.
        """
        n = self.n
        offset = n - 1 - col
        return [r + d + a for r, d, a in zip(
            self.rows,
            self.diagonals[offset:offset + n],
            self.antiDiagonals[col:col + n])]


def pickAtRandom(problem, scores, value):
    """A uniformly random row whose score equals 'value' (random ties matter:
    always taking the first one makes min-conflicts walk in circles)."""
    return problem.rng.choice([row for row, score in enumerate(scores) if score == value])


# ----------------------------------------------------------------------
# Greedy start: column-by-column placement
# ----------------------------------------------------------------------
def greedyInitialization(problem):
    """
    Build a board one column at a time. For each column, look at every row,
    count the conflicts with the queens already placed, and put the queen on a
    row with the fewest (ties broken at random).

    It never goes back, so it usually ends with a few conflicts left for
    min-conflicts to repair. Each queen is reported with placement=True, on one
    list that is filled in place (empty columns are None), so the GUI shows the
    board growing.
    """
    n = problem.n
    problem.setPhase("Greedy placement")
    state = [None] * n
    counts = LineCounter(n)
    for col in range(n):
        scores = counts.scoreColumn(col)
        problem.countEvaluations(n)
        row = pickAtRandom(problem, scores, min(scores))
        state[col] = row
        counts.add(col, row)
        problem.report(state, placement=True)
    return state


# ----------------------------------------------------------------------
# Min-conflicts
# ----------------------------------------------------------------------
def minConflictsSearch(problem, initialState=None, maxSteps=None):
    """
    Min-conflicts local search on a complete board.

        repeat:
            if no queen is attacked: done
            pick a random attacked queen
            move it to the row of its own column with the fewest conflicts
            (ties at random, its current row included)

    Start board: 'initialState' if given (empty columns are filled with random
    rows), otherwise problem.getStartState().

    Gives up (returns None) after maxSteps iterations; default 100*N + 1000.

    Two escape hatches, because small boards really do get stuck - N = 6 can
    shuffle the same five boards until the step budget runs out:

      * if many iterations in a row get nowhere - no drop in the number of
        attacked queens and no queen reaching a safe row - the chosen queen
        jumps to a random other row (one random-walk step);
      * if 50 + 5*N iterations pass without ever seeing fewer queens under
        attack than before, the search is circling a region it cannot leave,
        so it restarts from a fresh random board (problem.noteRestart()).
    """
    n = problem.n
    if n in (2, 3):
        return None
    problem.setPhase("Min-conflicts repair")
    rng = problem.rng

    if initialState is None:
        state = problem.getStartState()
    else:
        state = [rng.randrange(n) if row is None else row
                 for row in board.normalizeState(initialState, n)]
    if maxSteps is None:
        maxSteps = 100 * n + 1000

    counts = LineCounter(n, state)
    idle = 0                                   # iterations in a row that got nowhere
    previous = n + 1                           # attacked queens one iteration ago
    fewest = n + 1                             # fewest attacked queens since the last start
    lastGain = 0                               # the iteration that reached 'fewest'
    patience = 50 + 5 * n                      # iterations without a new 'fewest' = going in circles
    for step in range(maxSteps):
        problem.checkpoint()

        attacked = [col for col in range(n) if counts.isAttacked(col, state[col])]
        if not attacked:
            return state
        if len(attacked) < fewest:
            fewest, lastGain = len(attacked), step
        elif step - lastGain > patience:       # going in circles: start again
            problem.noteRestart()
            state[:] = problem.randomState()
            counts = LineCounter(n, state)
            problem.report(state)
            fewest, lastGain, idle = n + 1, step, 0
            continue

        col = rng.choice(attacked)
        oldRow = state[col]
        counts.remove(col, oldRow)             # lift the queen, then score its column
        scores = counts.scoreColumn(col)
        problem.countEvaluations(n)

        if idle > 4 + 2 * len(attacked):       # the escape hatch
            newRow = rng.randrange(n - 1)      # a random row, but not the one it is on
            if newRow >= oldRow:
                newRow += 1
            idle = 0
        else:
            newRow = pickAtRandom(problem, scores, min(scores))
        counts.add(col, newRow)

        if newRow != oldRow:
            state[col] = newRow
            problem.report(state)
        # "Getting somewhere" means fewer queens under attack than last time, or
        # this queen landing on a row nothing attacks. Counting moves instead
        # would never trigger the hatch: a board can shuffle the same queens
        # between the same few rows for ever without improving.
        if len(attacked) < previous or scores[newRow] == 0:
            idle = 0
        else:
            idle += 1
        previous = len(attacked)
    return None


# ----------------------------------------------------------------------
# Hill climbing
# ----------------------------------------------------------------------
def hillClimbingSearch(problem, sidewaysLimit=100, maxRestarts=None):
    """
    Steepest-ascent hill climbing with sideways moves and random restarts.

        each step: look at ALL N*(N-1) single-queen moves, take one of the best
            it lowers the number of attacking pairs  -> take it
            it keeps it the same (sideways)           -> take it, up to
                                                         'sidewaysLimit' in a row
            otherwise: local minimum -> restart from a fresh random board

    Every move is scored in O(1) from the LineCounter, but there are N*(N-1) of
    them per step, so this is only practical for small and medium N (the
    comparison stops it at N = 128). That is the point of comparing it with
    min-conflicts, which looks at one column per step.
    """
    n = problem.n
    if n in (2, 3):
        return None
    problem.setPhase("Hill climbing")
    rng = problem.rng
    if maxRestarts is None:
        maxRestarts = DEFAULT_RESTARTS
    stepLimit = 20 * n + 20 * (sidewaysLimit + 1)      # per restart, so it always ends
    notAMove = 3 * n + 1                               # bigger than any score

    state = problem.getStartState()
    for attempt in range(maxRestarts + 1):
        if attempt:
            problem.noteRestart()
            state = problem.randomState()
        counts = LineCounter(n, state)
        conflicts = problem.value(state)               # attacking pairs on the board
        sideways = 0

        for step in range(stepLimit):
            if conflicts == 0:
                return state
            problem.checkpoint()

            # Find the best move over the whole board.
            bestDelta = None
            bestMoves = []
            for col in range(n):
                scores = counts.scoreColumn(col)
                current = scores[state[col]] - 3       # the queen's own conflicts
                scores[state[col]] = notAMove          # staying put is not a move
                low = min(scores)
                delta = low - current                  # change in attacking pairs
                moves = [(col, row) for row, score in enumerate(scores) if score == low]
                if bestDelta is None or delta < bestDelta:
                    bestDelta, bestMoves = delta, moves
                elif delta == bestDelta:
                    bestMoves += moves
            problem.countEvaluations(n * (n - 1))

            if bestDelta < 0:
                sideways = 0
            elif bestDelta == 0 and sideways < sidewaysLimit:
                sideways += 1
            else:
                break                                  # local minimum: restart

            col, row = rng.choice(bestMoves)
            counts.remove(col, state[col])
            counts.add(col, row)
            state[col] = row
            conflicts += bestDelta
            problem.report(state)
    return None


# ----------------------------------------------------------------------
# Genetic algorithm
# ----------------------------------------------------------------------
def geneticAlgorithmSearch(problem, populationSize=100, maxGenerations=None,
                           mutationRate=None, tournamentSize=3, elitism=2):
    """
    A genetic algorithm over complete boards (the course's 8-queens example,
    for any N).

        individual   a board (list of N rows)
        fitness      N(N-1)/2 - attackingPairs; maximal exactly on a solution
        selection    tournament: the fittest of 'tournamentSize' random boards
        crossover    one cut point: child = parentA[:cut] + parentB[cut:]
        mutation     every gene jumps to a random row with probability
                     mutationRate (default 1/N, so about one gene per child)
        elitism      the best 'elitism' boards are copied unchanged

    The best board of each generation is reported, so 'moves' counts generations.
    Practical for small N only (the comparison stops it at N = 64).
    """
    n = problem.n
    if n in (2, 3):
        return None
    problem.setPhase("Genetic algorithm")
    rng = problem.rng
    if mutationRate is None:
        mutationRate = 1.0 / n                         # about one mutated gene per child
    if maxGenerations is None:
        maxGenerations = DEFAULT_GENERATIONS
    if n == 1:
        problem.report([0], placement=True)
        return [0]

    best = n * (n - 1) // 2                            # fitness of a solution
    elitism = max(0, min(elitism, populationSize - 1))  # leave room for a child
    population = [problem.randomState() for _ in range(populationSize)]

    def fitnessOf(individual):
        return best - attackingPairsHeuristic(individual)

    def tournament(fitness):
        contenders = [rng.randrange(populationSize) for _ in range(tournamentSize)]
        return population[max(contenders, key=fitness.__getitem__)]

    for generation in range(maxGenerations):
        problem.checkpoint()
        fitness = [fitnessOf(individual) for individual in population]
        problem.countEvaluations(populationSize)

        order = sorted(range(populationSize), key=fitness.__getitem__, reverse=True)
        champion = list(population[order[0]])
        problem.report(champion)
        if fitness[order[0]] == best:
            return champion

        children = [list(population[i]) for i in order[:elitism]]
        while len(children) < populationSize:
            mother, father = tournament(fitness), tournament(fitness)
            cut = rng.randrange(1, n)
            child = mother[:cut] + father[cut:]
            for gene in range(n):
                if rng.random() < mutationRate:
                    child[gene] = rng.randrange(n)
            children.append(child)
        population = children
    return None


# Abbreviations (as in the maze project)
greedy = greedyInitialization
mc = minConflictsSearch
hc = hillClimbingSearch
ga = geneticAlgorithmSearch