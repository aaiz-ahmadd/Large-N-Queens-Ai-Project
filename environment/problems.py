"""
problems.py
-----------
The formal problem formulation, and the instrumentation every algorithm talks
to.

FORMAL FORMULATION (complete-state / local search)

    Agent         A problem-solving agent that rearranges a whole board. It is
                  not situated in the board: it has no position, it simply
                  examines the current configuration and proposes a change.
    Environment   An N x N chessboard holding exactly N queens, one per
                  column. Fully observable (the agent sees every queen),
                  deterministic (a move has exactly one outcome), static
                  (nothing changes unless the agent moves a queen), discrete
                  and single-agent.
    State         state[col] = the row of the queen in column 'col'
                  (see board.py). |S| = N^N complete states.
    Start         Either a random complete board (randomState) or the board
                  produced by the greedy column-by-column placement in
                  search.py - the two starts the experiments compare.
    Actions       MOVE(col, row): put the queen of column 'col' on row 'row'
                  of that same column. N*(N-1) actions per state; the column
                  of a queen never changes, which is what makes the branching
                  factor linear in N rather than quadratic.
    Transition    result(state, (col, row)) = state with state[col] = row.
    Objective     attackingPairs(state), the number of pairs of queens that
                  attack each other. To be MINIMISED.
    Goal test     attackingPairs(state) == 0. Note there is no path cost to
                  optimise: every solution is equally good, only the effort
                  spent reaching one differs. getCostOfActions therefore just
                  counts moves, which is the "number of moves" the experiments
                  report.

ALTERNATIVE (constructive) FORMULATION - NOT IMPLEMENTED HERE
    The same puzzle can be posed as a constructive search: a state is a
    partial board with queens in columns 0..k-1, the actions place a queen in
    column k on a non-attacked row, and the goal is a complete board. That
    formulation is what backtracking search over a CSP uses, and it has the
    advantage that every state is consistent, so a solution is found at depth
    N without ever having to repair a mistake. It was not chosen because the
    registered scope of this project is local search: the interesting
    comparison (random versus greedy start, time, moves, success rate at large
    N) only exists for a complete-state formulation that can be repaired.
    board.py's partial states and problem.replayPlacements exist so that the
    greedy construction can still be shown queen by queen in the GUI.

THE CONTRACT WITH THE ALGORITHMS
    Algorithms in search.py must:
      * call problem.report(state) after every move and
        problem.report(state, placement=True) after every placement, which is
        what drives the live GUI and the move/placement counters;
      * call problem.checkpoint() in any loop iteration that does not report,
        so a long inner loop can still be stopped or timed out;
      * use problem.rng for every random decision (that is what makes a run
        reproducible from its seed) and problem.randomState() for restarts;
      * call problem.noteRestart() on a restart, problem.countEvaluations(k)
        for the candidate (queen, row) conflict computations they did, and
        problem.setPhase(label) when they enter a new stage.
    An algorithm that never calls report(), value(), checkpoint() or
    getSuccessors() CANNOT be stopped or timed out - the Stop button and the
    time limit are cooperative, because the worker thread is a plain Python
    thread and nothing can safely interrupt it from the outside.
"""

import random
from time import perf_counter

from . import board


class SearchTimeout(Exception):
    """Raised inside the algorithm when the time limit has been reached."""


class SearchStopped(Exception):
    """Raised inside the algorithm when the user pressed Stop."""


class SearchProblem:
    """
    The abstract interface of a search problem - the same four methods as the
    maze project, so a classical search would also be able to talk to it.
    Concrete problems implement them below.
    """

    def getStartState(self):
        """Returns the start state of the problem."""
        raise NotImplementedError

    def isGoalState(self, state):
        """Returns True if and only if 'state' is a goal state."""
        raise NotImplementedError

    def getSuccessors(self, state):
        """
        Returns a list of (successor, action, stepCost) triples. Calling this
        counts as EXPANDING 'state'.
        """
        raise NotImplementedError

    def getCostOfActions(self, actions):
        """Returns the total cost of a sequence of actions from the start."""
        raise NotImplementedError


class QueensProblem(SearchProblem):
    """
    The N-Queens environment plus all the instrumentation: counters, the time
    limit, the stop request and the observer that feeds the live display.

    The algorithms never touch the attributes directly; they go through
    report/value/checkpoint/countEvaluations/noteRestart/setPhase.
    """

    def __init__(self, n, seed=None):
        if n < 1:
            raise ValueError("N must be at least 1, got %r" % (n,))
        self.n = n
        self.seed = seed
        # Every random decision in every algorithm comes out of this one
        # generator, so (algorithm, n, seed) determines the whole run.
        self.rng = random.Random(seed)

        # Instrumentation --------------------------------------------------
        self.expanded = 0        # getSuccessors calls
        self.evaluations = 0     # candidate (queen, row) conflict computations
        self.placements = 0      # queens put on an empty column
        self.moves = 0           # queens moved within their column
        self.restarts = 0        # random restarts
        self.phase = 'idle'      # a label for the GUI ("Greedy placement", ...)
        self.lastState = None    # the most recently reported state
        self.observer = None     # callable(state, step), set by the GUI

        self._timeout = None
        self._deadline = None
        self.excused = 0.0       # seconds spent not computing (animation, pause)
        self._stopRequested = False

    # ------------------------------------------------------------------
    # Stopping: the time limit and the Stop button
    # ------------------------------------------------------------------
    def setTimeout(self, seconds):
        """Give the search 'seconds' from now on. None/0 removes the limit."""
        self._timeout = seconds or None
        self._deadline = perf_counter() + seconds if seconds else None

    def extendDeadline(self, seconds):
        """Give the run 'seconds' more time (GUI sleep / pause is not computing)."""
        self.excused += seconds
        if self._deadline is not None:
            self._deadline += seconds

    def requestStop(self):
        """Ask the running algorithm to stop at its next checkpoint."""
        self._stopRequested = True

    def checkpoint(self):
        """
        Raise SearchStopped or SearchTimeout if the run should end. Called
        from report(), from value() and directly by every algorithm loop.
        """
        if self._stopRequested:
            raise SearchStopped("stopped after %d steps" % (self.placements + self.moves))
        if self._deadline is not None and perf_counter() > self._deadline:
            raise SearchTimeout("time limit of %gs reached after %d steps"
                                % (self._timeout, self.placements + self.moves))

    def timeLeft(self):
        """Seconds left before the deadline (None if there is no limit)."""
        if self._deadline is None:
            return None
        return self._deadline - perf_counter()

    # ------------------------------------------------------------------
    # The step hook
    # ------------------------------------------------------------------
    def report(self, state, placement=False):
        """
        "I have just changed the board." Counts the step, remembers the state,
        checks whether the run should end and notifies the observer.

        This is called once per queen move, which at N = 10000 means hundreds
        of thousands of calls, so it does as little as possible: no copying
        (the observer gets the live list and copies it if it needs to) and no
        formatting.
        """
        if placement:
            self.placements += 1
        else:
            self.moves += 1
        self.lastState = state
        self.checkpoint()
        observer = self.observer
        if observer is not None:
            observer(state, self.placements + self.moves)

    def setPhase(self, label):
        """Name the stage the algorithm has just entered (shown in the GUI)."""
        self.phase = label

    # ------------------------------------------------------------------
    # Objective and counters
    # ------------------------------------------------------------------
    def value(self, state):
        """
        The objective: the number of attacking pairs on 'state'. Counts as one
        evaluation and is a checkpoint, so an algorithm that only ever
        evaluates can still be stopped.
        """
        self.evaluations += 1
        self.checkpoint()
        return board.attackingPairs(state)

    def countEvaluations(self, k=1):
        """
        Record that the algorithm evaluated k candidate (queen, row) squares.
        The algorithms keep incremental counters instead of calling value(),
        so they report their own work with this.
        """
        self.evaluations += k

    def noteRestart(self):
        """Record a random restart."""
        self.restarts += 1

    def stats(self):
        """The counters, as a plain dict (what the CSV and the table print)."""
        return {
            'placements': self.placements,
            'moves': self.moves,
            'steps': self.placements + self.moves,
            'evaluations': self.evaluations,
            'restarts': self.restarts,
            'expanded': self.expanded,
        }

    # ------------------------------------------------------------------
    def replayPlacements(self, state):
        """
        Report 'state' column by column as if it had just been built, so the
        GUI can animate a board that was not produced by a search (the 'known'
        baseline and the "Show known solution" button).

        Without an observer there is nobody to animate for, so this is a no-op
        and the counters stay clean - that is why 'known' shows 0 moves in the
        comparison table: it does no work at all.
        """
        if self.observer is None or state is None:
            return
        partial = [None] * self.n
        for col in range(min(self.n, len(state))):
            partial[col] = state[col]
            self.report(partial, placement=True)


class QueensLocalSearchProblem(QueensProblem):
    """
    N-Queens in the complete-state formulation used by min-conflicts, hill
    climbing and the genetic algorithm.

    'initial' is an optional starting board (possibly partial, i.e. with None
    entries) coming from the GUI's current board or from --start board.
    'permutation=True' makes the random starts row-conflict-free permutations;
    the default False is the plain random start the experiments measure.
    """

    # getSuccessors refuses to build the successor list above this size.
    SUCCESSOR_LIMIT = 40

    def __init__(self, n, seed=None, initial=None, permutation=False):
        QueensProblem.__init__(self, n, seed)
        # Copied AND normalised: a caller's board may be the wrong length or
        # hold rows that do not exist on an n x n board (see board.py).
        self.initial = board.normalizeState(initial, n) if initial is not None else None
        self.permutation = permutation

    def getStartState(self):
        """
        A FRESH start state - never a reference to something the problem keeps,
        because the algorithms mutate the board they are given in place.

        With an 'initial' board the empty columns are filled in uniformly at
        random; otherwise the whole board is random.
        """
        if self.initial is None:
            return self.randomState()
        randrange = self.rng.randrange
        state = list(self.initial)
        for col in range(self.n):
            if state[col] is None:
                state[col] = randrange(self.n)
        return state

    def randomState(self):
        """A fresh random complete board (used for restarts)."""
        return board.randomState(self.n, self.rng, self.permutation)

    def isGoalState(self, state):
        """True when no two queens attack each other. Counts as one evaluation."""
        return self.value(state) == 0

    def actions(self, state):
        """
        Lazily yield every legal (col, row) move: move the queen of one column
        to a different row of that column. There are N*(N-1) of them, which is
        why this is a generator - at N = 1000 materialising the list would
        cost a million tuples per step.
        """
        for col in range(self.n):
            current = state[col]
            for row in range(self.n):
                if row != current:
                    yield (col, row)

    def result(self, state, action):
        """A COPY of 'state' with the move applied."""
        col, row = action
        successor = list(state)
        successor[col] = row
        return successor

    def getSuccessors(self, state):
        """
        The classical interface: every successor, materialised. This is only
        offered for N <= 40.

        Each state has N*(N-1) successors and each successor is a list of N
        integers, so one expansion costs O(N^3) memory - 10^9 integers at
        N = 1000. The local searches never need it: they use the LineCounter
        in search.py to score a candidate move with three look-ups, without
        ever building the successor state.
        """
        if self.n > self.SUCCESSOR_LIMIT:
            raise ValueError(
                "getSuccessors is only available for N <= %d (N is %d): a single "
                "expansion builds N*(N-1) boards of N integers each, which is "
                "O(N^3) memory. Use actions()/result(), or a local search that "
                "scores moves with incremental counters."
                % (self.SUCCESSOR_LIMIT, self.n))
        self.expanded += 1
        self.checkpoint()
        return [(self.result(state, action), action, 1)
                for action in self.actions(state)]

    def getCostOfActions(self, actions):
        """
        Every move costs 1, so the cost of a plan is the number of moves it
        contains. None (no plan) costs infinitely much.
        """
        if actions is None:
            return float('inf')
        return len(actions)


def buildProblem(n, seed=None, initial=None, timeout=None, observer=None):
    """
    The one factory the rest of the project uses: a QueensLocalSearchProblem
    with its time limit and observer already attached.
    """
    problem = QueensLocalSearchProblem(n, seed=seed, initial=initial)
    if timeout:
        problem.setTimeout(timeout)
    problem.observer = observer
    return problem
