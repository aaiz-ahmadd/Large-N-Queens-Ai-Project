"""
algorithms.py
-------------
The glue between the environment, the algorithms and the two front ends.

Everything that needs to know "which algorithms exist", "what does a run
return" and "what does the comparison measure" asks this module, so neither
runner.py nor environment/display.py has to import search.py at all. The GUI
receives REGISTRY and run() as arguments; that is the whole coupling.

A RESULT is a plain dict:
    status        'solved'   a validated solution
                  'failure'  the algorithm returned None (gave up, or N=2/3)
                  'invalid'  it returned a board that is not a solution (a bug)
                  'timeout'  the time limit was reached
                  'stopped'  the user pressed Stop
                  'error'    an unexpected exception (traceback on stderr)
    state         the final board (problem.lastState on timeout/stop)
    time          seconds, perf_counter, INCLUDING the construction of the
                  start state - otherwise the greedy start would look free
                  when compared against the random start - but EXCLUDING the
                  time the GUI spent animating or paused (problem.excused)
    message       one human-readable line
    stats         problem.stats(): placements, moves, steps, evaluations,
                  restarts, expanded
    conflictsLeft attacking pairs on the final board (None if there is none)
"""

import sys
import time
import traceback

import search
from environment import board
from environment.problems import SearchStopped, SearchTimeout, buildProblem

# The algorithms offered by the CLI and by the GUI dropdown, in display order.
#   takesStart - whether "Start from" (random / greedy / current board) means
#                anything for this algorithm.
REGISTRY = {
    'minconflicts': {
        'label': "Min-conflicts",
        'takesStart': True,
        'blurb': "Repair a complete board: move a random attacked queen to the "
                 "least-conflicting row of its column.",
    },
    'hillclimb': {
        'label': "Hill climbing (random restarts)",
        'takesStart': False,
        'blurb': "Steepest ascent over all single-queen moves, sideways moves "
                 "on plateaus, random restart at a local minimum.",
    },
    'ga': {
        'label': "Genetic algorithm",
        'takesStart': False,
        'blurb': "Population of boards: tournament selection, single-point "
                 "crossover, per-gene mutation, elitism.",
    },
    'known': {
        'label': "Known solution (formula baseline, no search)",
        'takesStart': False,
        'blurb': "The closed-form construction. No search at all - the "
                 "yardstick the searches are measured against.",
    },
}

# Where a start state can come from.
STARTS = ('random', 'greedy', 'board')

# The configurations the comparison runs, in table order.
CONFIGS = [
    ('minconflicts', 'random'),
    ('minconflicts', 'greedy'),
    ('hillclimb', None),
    ('ga', None),
    ('known', None),
]

# Above these board sizes a configuration is skipped by --compare, so that a
# comparison finishes in reasonable time. --all-sizes ignores them.
SIZE_CAPS = {
    'hillclimb': 128,
    'ga': 64,
}


def algorithmLabel(key):
    """The human-readable name of an algorithm."""
    return REGISTRY[key]['label']


def configLabel(key, start=None):
    """The name of a (algorithm, start) configuration, as used in the table."""
    if start and REGISTRY[key]['takesStart']:
        return "%s [%s start]" % (REGISTRY[key]['label'], start)
    return REGISTRY[key]['label']


def startState(problem, start):
    """
    Build the start state for min-conflicts. This is part of the measured
    time, which is the whole point of the random-versus-greedy comparison.
    """
    if start == 'greedy':
        return search.greedyInitialization(problem)
    if start == 'board':
        if problem.initial is None:
            raise ValueError("start='board' needs an initial board "
                             "(buildProblem(..., initial=...))")
        # A copy: the algorithms mutate the board they are handed, and the
        # problem's own 'initial' has to survive for a second run.
        return list(problem.initial)
    if start in (None, 'random'):
        return problem.getStartState()
    raise ValueError("Unknown start: %r (expected one of %s)" % (start, ', '.join(STARTS)))


def _knownSolution(problem):
    """The 'known' baseline: the formula, plus the animation for the GUI."""
    problem.setPhase("Known solution (formula)")
    state = board.explicitSolution(problem.n)
    if state is None:
        return None
    problem.replayPlacements(state)
    return state


def _dispatch(key, problem, start):
    """Call the algorithm. Everything that can go wrong is caught by run()."""
    if key == 'minconflicts':
        return search.minConflictsSearch(problem, startState(problem, start))
    if key == 'hillclimb':
        return search.hillClimbingSearch(problem)
    if key == 'ga':
        return search.geneticAlgorithmSearch(problem)
    if key == 'known':
        return _knownSolution(problem)
    raise ValueError("Unknown algorithm: %r" % (key,))


def run(key, problem, start='random'):
    """
    Run one algorithm on one problem and describe what happened. Never raises
    for an algorithm's own failure: the GUI calls this on a worker thread and
    must always get a result back.
    """
    if key not in REGISTRY:
        raise ValueError("Unknown algorithm: %r (known: %s)"
                         % (key, ', '.join(REGISTRY)))
    if not REGISTRY[key]['takesStart']:
        start = None

    n = problem.n
    status = None
    message = ''
    state = None
    begin = time.perf_counter()
    try:
        state = _dispatch(key, problem, start)
    except SearchTimeout as exception:
        status, message = 'timeout', str(exception)
    except SearchStopped as exception:
        status, message = 'stopped', str(exception)
    except Exception as exception:                    # a bug, not a failure
        status = 'error'
        message = "%s: %s" % (type(exception).__name__, exception)
        traceback.print_exc(file=sys.stderr)
    elapsed = time.perf_counter() - begin - problem.excused

    if status is None:
        if state is None:
            status = 'failure'
            message = ("no solution exists for N=2 and N=3" if n in (2, 3)
                       else "not solved within the limits (step budget exhausted)")
        elif board.isSolution(state, n):
            status, message = 'solved', "solved"
        else:
            status = 'invalid'
            message = ("the algorithm returned a board that is not a solution "
                       "(%d attacking pairs)" % board.attackingPairs(state))
    else:
        # The algorithm was interrupted; the best we have is its last board.
        state = list(problem.lastState) if problem.lastState is not None else None

    return {
        'algorithm': key,
        'start': start,
        'n': n,
        'status': status,
        'state': state,
        'time': elapsed,
        'message': message,
        'stats': problem.stats(),
        'conflictsLeft': None if state is None else board.attackingPairs(state),
    }


def solve(key, n, start='random', seed=None, timeout=None, initial=None, observer=None):
    """buildProblem + run, for callers that do not need the problem first."""
    problem = buildProblem(n, seed=seed, initial=initial, timeout=timeout,
                           observer=observer)
    result = run(key, problem, start)
    result['problem'] = problem
    result['seed'] = seed
    return result
