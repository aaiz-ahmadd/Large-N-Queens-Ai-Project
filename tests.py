"""
tests.py
--------
The whole project's test suite: plain asserts, no framework.

    python tests.py

Every test is run even if an earlier one failed; the exit code is non-zero if
anything failed or raised. Tests are grouped into
  * the framework: board scoring, the formula oracle, the problem's
    instrumentation (timeout, stop, seeding), the result contract, the import
    graph and a GUI smoke test;
  * the solvers: every algorithm actually has to solve boards, at fixed seeds,
    including N = 1000.
"""

import ast
import contextlib
import io
import os
import sys
import time

import algorithms
import heuristics
import runner
import search
from environment import board
from environment.problems import (QueensLocalSearchProblem, SearchStopped,
                                  SearchTimeout, buildProblem)

HERE = os.path.dirname(os.path.abspath(__file__))
PASSED = []
FAILED = []
SKIPPED = []


# ======================================================================
# The framework
# ======================================================================
def testAttackingPairs():
    assert board.attackingPairs([]) == 0
    assert board.attackingPairs([0]) == 0
    assert board.attackingPairs([0, 1]) == 1              # a diagonal
    assert board.attackingPairs([0, 2]) == 0              # a legal 2-queen pair
    assert board.attackingPairs([1, 3, 0, 2]) == 0        # the 4-queens solution
    assert board.attackingPairs([0, 0, 0, 0]) == 6        # one row, 4 choose 2
    assert board.attackingPairs([0, 1, 2, 3]) == 6        # one diagonal
    assert board.attackingPairs([3, 2, 1, 0]) == 6        # the other diagonal
    assert board.attackingPairs([0, None, 2]) == 1        # partial: a diagonal
    assert board.attackingPairs([None, None]) == 0
    assert board.attackingPairs([0, 0, 1]) == 2           # row pair + diagonal

    assert board.attackedColumns([1, 3, 0, 2]) == set()
    # columns 0 and 1 share row 0; columns 0 and 2 share the '\' diagonal 0
    assert board.attackedColumns([0, 0, 2]) == {0, 1, 2}
    assert board.attackedColumns([0, 2, None, None]) == set()
    assert board.placedCount([0, None, 2]) == 2

    partial = [0, 2, None, None]                          # a legal partial board
    assert board.conflictsAt(partial, 2, 1) == 1          # diagonal from (1, 2)
    assert board.conflictsAt(partial, 3, 1) == 0
    assert board.isSafe(partial, 3, 1) is True
    assert board.isSafe(partial, 2, 1) is False
    assert board.conflictsAt(partial, 0, 2) == 1          # ignores column 0's own
    assert board.isSolution([1, 3, 0, 2], 4) is True
    assert board.isSolution([1, 3, 0], 4) is False        # incomplete
    assert board.isSolution([1, 3, None, 2], 4) is False  # an empty column
    assert board.isSolution([1, 3, 0, 9], 4) is False     # out of range
    assert board.isSolution([0, 1, 2, 3], 4) is False     # attacking

    # the heuristics agree with the board
    assert heuristics.attackingPairsHeuristic([0, 0, 0, 0]) == 6
    assert heuristics.nullHeuristic([0, 0, 0, 0]) == 0

    assert board.toText([0, 0, 2], 3) == "X X .\n. . .\n. . X"
    assert board.toText([1, 3, 0, 2], 4).count('Q') == 4


def testExplicitSolution():
    assert board.explicitSolution(1) == [0]
    assert board.explicitSolution(2) is None
    assert board.explicitSolution(3) is None
    for n in range(4, 601):
        solution = board.explicitSolution(n)
        assert board.isSolution(solution, n), "explicitSolution(%d) is not a solution" % n
    for n in (1000, 10001, 100002, 100003):
        solution = board.explicitSolution(n)
        assert board.isSolution(solution, n), "explicitSolution(%d) is not a solution" % n


def testRandomState():
    first = board.randomState(50, __import__('random').Random(3))
    second = board.randomState(50, __import__('random').Random(3))
    assert first == second                      # the seed decides
    assert len(first) == 50 and all(0 <= row < 50 for row in first)
    permutation = board.randomState(60, __import__('random').Random(1), permutation=True)
    assert sorted(permutation) == list(range(60))


def testTimeoutAndStop():
    # report() honours the time limit
    problem = buildProblem(20, seed=0, timeout=0.01)
    time.sleep(0.02)
    try:
        problem.report([0] * 20)
        assert False, "report() ignored the time limit"
    except SearchTimeout:
        pass
    # value() honours it too
    problem = buildProblem(20, seed=0, timeout=0.01)
    time.sleep(0.02)
    try:
        problem.value([0] * 20)
        assert False, "value() ignored the time limit"
    except SearchTimeout:
        pass
    # and so does getSuccessors()
    problem = buildProblem(10, seed=0, timeout=0.01)
    time.sleep(0.02)
    try:
        problem.getSuccessors([0] * 10)
        assert False, "getSuccessors() ignored the time limit"
    except SearchTimeout:
        pass

    # requestStop stops all three
    for call in ('report', 'value', 'getSuccessors'):
        problem = buildProblem(10, seed=0)
        problem.requestStop()
        try:
            getattr(problem, call)([0] * 10)
            assert False, "%s() ignored requestStop()" % call
        except SearchStopped:
            pass

    # a whole search stops and times out through the result contract
    problem = buildProblem(400, seed=0, timeout=0.0005)
    result = algorithms.run('minconflicts', problem, 'random')
    assert result['status'] in ('timeout', 'solved'), result['status']
    problem = buildProblem(2000, seed=0)
    problem.requestStop()
    result = algorithms.run('minconflicts', problem, 'random')
    assert result['status'] == 'stopped', result


def testDeadlineExtension():
    """Time spent animating or paused must not eat the time limit."""
    problem = buildProblem(20, seed=0, timeout=0.05)
    time.sleep(0.1)
    try:
        problem.checkpoint()
        assert False, "checkpoint() ignored the expired time limit"
    except SearchTimeout:
        pass
    # the same run, but the 0.1 s was the GUI sleeping rather than the search
    problem = buildProblem(20, seed=0, timeout=0.05)
    time.sleep(0.1)
    problem.extendDeadline(0.1)
    problem.checkpoint()                        # must not raise
    assert problem.excused == 0.1
    # and it is taken off the reported time
    result = algorithms.solve('known', 12, seed=0, timeout=5)
    assert result['time'] >= 0


def testSuccessors():
    problem = QueensLocalSearchProblem(6, seed=0)
    successors = problem.getSuccessors([0, 1, 2, 3, 4, 5])
    assert len(successors) == 6 * 5
    assert problem.expanded == 1
    state, action, cost = successors[0]
    col, row = action
    assert state[col] == row and cost == 1
    assert state is not successors[1][0]
    assert problem.getCostOfActions([(0, 1), (2, 3)]) == 2
    assert problem.getCostOfActions(None) == float('inf')
    assert list(problem.actions([0] * 6)).count((0, 0)) == 0      # not a move
    assert len(list(problem.actions([0] * 6))) == 6 * 5
    assert problem.result([0, 0], (1, 1)) == [0, 1]
    big = QueensLocalSearchProblem(41, seed=0)
    try:
        big.getSuccessors([0] * 41)
        assert False, "getSuccessors should refuse N = 41"
    except ValueError as exception:
        assert "N <= 40" in str(exception)


def testStartStates():
    problem = QueensLocalSearchProblem(30, seed=11)
    first = problem.getStartState()
    assert first is not problem.getStartState()           # a fresh list
    assert len(first) == 30 and None not in first
    sameSeed = QueensLocalSearchProblem(30, seed=11).getStartState()
    assert first == sameSeed                              # seeded, reproducible
    assert QueensLocalSearchProblem(30, seed=12).getStartState() != first

    partial = [None] * 8
    partial[2] = 5
    partial[7] = 0
    problem = QueensLocalSearchProblem(8, seed=1, initial=partial)
    start = problem.getStartState()
    assert start[2] == 5 and start[7] == 0                # kept
    assert None not in start                              # the rest filled in
    assert problem.initial is not partial                 # copied, not aliased
    assert len(problem.randomState()) == 8


def testKnownBaselineAnimates():
    seen = []
    result = algorithms.solve('known', 12, seed=0, timeout=5,
                              observer=lambda state, step: seen.append((list(state), step)))
    assert result['status'] == 'solved', result
    assert board.isSolution(result['state'], 12)
    assert result['stats']['placements'] == 12            # one report per queen
    assert result['stats']['moves'] == 0                  # it does not search
    assert result['stats']['steps'] == 12
    assert len(seen) == 12
    assert [step for _, step in seen] == list(range(1, 13))
    assert [board.placedCount(state) for state, _ in seen] == list(range(1, 13))
    assert seen[0][0][1] is None                          # partial boards

    # without an observer nothing is replayed and no counter moves
    quiet = algorithms.solve('known', 12, seed=0, timeout=5)
    assert quiet['status'] == 'solved' and quiet['stats']['steps'] == 0


def testSameSeedSameRun():
    for key in algorithms.REGISTRY:
        n = 8 if key != 'minconflicts' else 60
        first = algorithms.solve(key, n, start='random', seed=4, timeout=30)
        second = algorithms.solve(key, n, start='random', seed=4, timeout=30)
        assert first['state'] == second['state'], "%s is not reproducible" % key
        assert first['stats'] == second['stats'], "%s counters differ" % key
    # the greedy start is reproducible as well
    first = algorithms.solve('minconflicts', 200, start='greedy', seed=9, timeout=30)
    second = algorithms.solve('minconflicts', 200, start='greedy', seed=9, timeout=30)
    assert first['state'] == second['state'] and first['stats'] == second['stats']


def testTinyBoards():
    for key in algorithms.REGISTRY:
        result = algorithms.solve(key, 1, start='random', seed=0, timeout=5)
        assert result['status'] == 'solved' and result['state'] == [0], (key, result)
        for n in (2, 3):
            begin = time.perf_counter()
            result = algorithms.solve(key, n, start='random', seed=0, timeout=5)
            elapsed = time.perf_counter() - begin
            assert result['status'] == 'failure', (key, n, result['status'])
            assert "no solution exists" in result['message']
            assert elapsed < 1.0, "%s took %.2fs to give up on N=%d" % (key, elapsed, n)
    # the greedy start must not hang on them either
    result = algorithms.solve('minconflicts', 3, start='greedy', seed=0, timeout=5)
    assert result['status'] == 'failure'


def testResultContract():
    result = algorithms.solve('minconflicts', 40, start='greedy', seed=2, timeout=10)
    for field in ('algorithm', 'start', 'n', 'status', 'state', 'time', 'message',
                  'stats', 'conflictsLeft'):
        assert field in result, "result is missing %r" % field
    assert result['time'] > 0 and result['conflictsLeft'] == 0
    assert result['stats']['placements'] == 40        # the greedy start is counted
    assert result['stats']['steps'] == (result['stats']['placements']
                                        + result['stats']['moves'])
    try:
        algorithms.run('nonsense', buildProblem(8))
        assert False, "run() accepted an unknown algorithm"
    except ValueError:
        pass
    # a bad request is reported, not raised: the GUI must always get a result
    with contextlib.redirect_stderr(io.StringIO()):
        bad = algorithms.solve('minconflicts', 8, start='board', seed=0, timeout=5)
    assert bad['status'] == 'error' and 'initial board' in bad['message'], bad
    # unexpected exceptions become status 'error' instead of crashing the GUI
    problem = buildProblem(8, seed=0)
    problem.getStartState = lambda: 1 / 0
    with contextlib.redirect_stderr(io.StringIO()):
        result = algorithms.run('minconflicts', problem, 'random')
    assert result['status'] == 'error' and 'ZeroDivisionError' in result['message']


def testCompareCli():
    output = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
        code = runner.main(['--compare', '--sizes', '6', '8', '--runs', '2',
                            '--timeout', '5', '--seed', '0'])
    text = output.getvalue()
    assert code == 0
    assert "Min-conflicts [random start]" in text
    assert "Min-conflicts [greedy start]" in text
    assert "Genetic algorithm" in text and "Hill climbing" in text
    assert "Success %" in text
    # the caps are reported rather than silently dropped
    output = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
        runner.main(['--compare', '--sizes', '200', '--runs', '1', '--timeout', '5'])
    assert "(skipped: above cap)" in output.getvalue()
    # -q and --list must work too
    for argv in (['-a', 'known', '-n', '12', '-q'], ['--list'],
                 ['-a', 'minconflicts', '-n', '40', '-t', '--seed', '1']):
        with contextlib.redirect_stdout(io.StringIO()):
            assert runner.main(argv) == 0, argv


def testImportGraph():
    """environment/ must never import the algorithms."""
    forbidden = {'search', 'heuristics', 'algorithms'}
    folder = os.path.join(HERE, 'environment')
    checked = 0
    for name in sorted(os.listdir(folder)):
        if not name.endswith('.py'):
            continue
        checked += 1
        with open(os.path.join(folder, name)) as handle:
            tree = ast.parse(handle.read(), filename=name)
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or '']
            for module in names:
                root = module.split('.')[0]
                assert root not in forbidden, \
                    "environment/%s imports %s - the environment must not " \
                    "depend on the algorithms" % (name, module)
    assert checked >= 5, "expected five modules in environment/, found %d" % checked


def testSpeedSlider():
    """The speed slider: position 0 is the slowest, 100 is no sleep at all."""
    try:
        import tkinter as tk
    except Exception as exception:
        SKIPPED.append("speed slider test (no tkinter: %s)" % exception)
        return
    try:
        root = tk.Tk()
    except Exception as exception:
        SKIPPED.append("speed slider test (no display: %s)" % exception)
        return
    from environment.display import QueensApp, msToPosition, positionToMs
    app = None
    try:
        app = QueensApp(algorithms.REGISTRY, algorithms.run, root=root, n=8)
        root.update()
        app._onSpeedSlider(0)
        assert app.speedDelay == 0.5, app.speedDelay
        app._onSpeedSlider(100)
        assert app.speedDelay == 0 and app.speedLabel.cget('text') == "max", app.speedDelay
        # setting the milliseconds moves the thumb to match
        app.speedVar.set(120)
        app._onSpeed()
        assert abs(app.speedPos.get() - msToPosition(120)) < 0.1, app.speedPos.get()
        assert app.speedDelay == 0.12, app.speedDelay
        # position and milliseconds are inverses of each other
        for milliseconds in range(0, 501, 5):
            assert abs(positionToMs(msToPosition(milliseconds)) - milliseconds) <= 1, milliseconds
    finally:
        if app is not None:
            app.onClose()
        else:
            root.destroy()


def testGuiSmoke():
    """Build the window, change N, click a square, run 'known' live."""
    try:
        import tkinter as tk
    except Exception as exception:
        SKIPPED.append("GUI smoke test (no tkinter: %s)" % exception)
        return
    try:
        root = tk.Tk()
    except Exception as exception:
        SKIPPED.append("GUI smoke test (no display: %s)" % exception)
        return
    from environment.display import QueensApp
    app = None
    try:
        root.geometry("1100x760")
        app = QueensApp(algorithms.REGISTRY, algorithms.run, root=root, n=8)
        root.update()
        assert app.n == 8 and len(app.state) == 8
        assert len(app.queenItems) == 8

        app.setSize(12)
        root.update()
        assert app.n == 12 and app.state == [None] * 12
        assert len(app.queenItems) == 12, "the queen layer was not rebuilt"

        # a click places that column's queen, a second click removes it
        event = type('Event', (), {})()
        event.x = app.originX + 3.5 * app.cell
        event.y = app.originY + 5.5 * app.cell
        app.onCanvasClick(event)
        root.update()
        assert app.state[3] == 5, app.state
        app.onCanvasClick(event)
        assert app.state[3] is None

        app.onRandomize()
        root.update()
        assert board.placedCount(app.state) == 12

        # run the formula baseline through the worker thread and the observer
        app.algorithmVar.set(algorithms.REGISTRY['known']['label'])
        app.speedVar.set(0)
        app._onSpeed(None)
        app.onShowKnown()
        deadline = time.perf_counter() + 20
        while app.running and time.perf_counter() < deadline:
            root.update()
            time.sleep(0.01)
        root.update()
        assert not app.running, "the worker thread never finished"
        assert app._lastResult == "SOLVED", app._lastResult
        assert board.isSolution(app.state, 12), app.state
        assert app.problem.stats()['placements'] == 12
        assert "Result          SOLVED" in app.statusLabel.cget('text')

        # and a real search, with the live view running
        app.algorithmVar.set(algorithms.REGISTRY['minconflicts']['label'])
        app.startVar.set(app.startLabels['greedy'])
        app.seedVar.set('3')
        app.onSolve()
        deadline = time.perf_counter() + 30
        while app.running and time.perf_counter() < deadline:
            root.update()
            time.sleep(0.01)
        root.update()
        assert not app.running and app._lastResult == "SOLVED", app._lastResult
        assert board.isSolution(app.state, 12)
        assert app.problem.stats()['placements'] == 12
    finally:
        if app is not None:
            app.onClose()
        else:
            root.destroy()


# ======================================================================
# The solvers
# ======================================================================
def testMinConflictsRandomStart():
    for n in (4, 8, 20, 50, 200, 1000):
        for seed in (0, 1, 2):
            result = algorithms.solve('minconflicts', n, start='random',
                                      seed=seed, timeout=60)
            assert result['status'] == 'solved', (n, seed, result['status'], result['message'])
            assert board.isSolution(result['state'], n)


def testMinConflictsGreedyStart():
    for n in (4, 8, 20, 50, 200, 1000):
        for seed in (0, 1, 2):
            result = algorithms.solve('minconflicts', n, start='greedy',
                                      seed=seed, timeout=60)
            assert result['status'] == 'solved', (n, seed, result['status'], result['message'])
            assert board.isSolution(result['state'], n)
            assert result['stats']['placements'] == n


def testMinConflictsSmallBoards():
    """
    Small boards are where min-conflicts cycles, so every size from 4 to 15 is
    run with both starts and thirty seeds - 720 runs, all of which must solve.
    """
    for n in range(4, 16):
        for start in ('random', 'greedy'):
            for seed in range(30):
                result = algorithms.solve('minconflicts', n, start=start,
                                          seed=seed, timeout=10)
                assert result['status'] == 'solved', \
                    "N=%d %s start seed=%d -> %s" % (n, start, seed, result['status'])
                assert board.isSolution(result['state'], n)


def testMinConflictsFromBoard():
    # a user-supplied board: all queens on row 0, plus two empty columns
    initial = [0] * 20
    initial[4] = None
    initial[11] = None
    result = algorithms.solve('minconflicts', 20, start='board', seed=0,
                              timeout=60, initial=initial)
    assert result['status'] == 'solved', result
    assert board.isSolution(result['state'], 20)
    # a complete legal board is already a solution and needs no move
    solution = board.explicitSolution(20)
    result = algorithms.solve('minconflicts', 20, start='board', seed=0,
                              timeout=60, initial=solution)
    assert result['status'] == 'solved' and result['stats']['moves'] == 0
    assert result['state'] == solution

    # A board from outside may be the wrong length or hold rows that do not
    # exist here; it must be normalised, not fed to the line counters, which
    # index straight into fixed-size arrays.
    assert board.normalizeState([0, 1, 2, 3, 4, 5], 4) == [0, 1, 2, 3]
    assert board.normalizeState([0], 4) == [0, None, None, None]
    assert board.normalizeState([99, -1, 'x', True, None], 4) == [None] * 4
    assert board.normalizeState(None, 3) == [None, None, None]
    for junk in ([0, 1, 2, 3, 9, 9, 9], [0], [-1, 20, None, 2], []):
        problem = buildProblem(4, seed=0, initial=junk)
        assert len(problem.getStartState()) == 4
        result = algorithms.run('minconflicts', buildProblem(4, seed=1, initial=junk), 'board')
        assert result['status'] == 'solved', (junk, result['status'], result['message'])
        assert board.isSolution(result['state'], 4)
    # and the same board handed straight to the algorithm
    state = search.minConflictsSearch(buildProblem(4, seed=2), [0, 1, 2, 3, 9, 9])
    assert board.isSolution(state, 4), state


def testSearchAliases():
    """The short names at the bottom of search.py point at the real functions."""
    assert search.mc is search.minConflictsSearch
    assert search.hc is search.hillClimbingSearch
    assert search.ga is search.geneticAlgorithmSearch
    assert search.greedy is search.greedyInitialization


def testGreedyPlacement():
    for n in (8, 50, 300):
        problem = buildProblem(n, seed=5)
        state = search.greedyInitialization(problem)
        assert len(state) == n and None not in state
        assert problem.stats()['placements'] == n
        # it is a greedy pass, not a solver: it may leave conflicts, but it
        # must leave far fewer than a random board of the same size
        greedyPairs = board.attackingPairs(state)
        randomPairs = board.attackingPairs(board.randomState(n, problem.rng))
        assert greedyPairs <= randomPairs, (n, greedyPairs, randomPairs)
    # every queen sits on a least-conflicting row given the ones before it
    problem = buildProblem(40, seed=1)
    state = search.greedyInitialization(problem)
    for col in range(1, 40):
        partial = state[:col] + [None] * (40 - col)
        chosen = board.conflictsAt(partial, col, state[col])
        best = min(board.conflictsAt(partial, col, row) for row in range(40))
        assert chosen == best, "column %d is not on a best row" % col


def testHillClimbing():
    for n in (4, 8, 12):
        for seed in (0, 1, 2):
            result = algorithms.solve('hillclimb', n, seed=seed, timeout=60)
            assert result['status'] == 'solved', (n, seed, result['status'])
            assert board.isSolution(result['state'], n)


def testGeneticAlgorithm():
    """
    The GA is genuinely probabilistic: with a population of 100 and these
    parameters it solves 8-queens in most but not all runs, so the test
    requires at least one success out of several fixed seeds (and insists that
    every run is at least honest about what it returned).
    """
    for n in (4, 8):
        successes = 0
        for seed in (0, 1, 2, 3, 4):
            result = algorithms.solve('ga', n, seed=seed, timeout=60)
            assert result['status'] in ('solved', 'failure'), result['status']
            if result['status'] == 'solved':
                assert board.isSolution(result['state'], n)
                successes += 1
        assert successes >= 1, "the genetic algorithm never solved N=%d" % n


# ======================================================================
TESTS = [
    testAttackingPairs,
    testExplicitSolution,
    testRandomState,
    testTimeoutAndStop,
    testDeadlineExtension,
    testSuccessors,
    testStartStates,
    testKnownBaselineAnimates,
    testSameSeedSameRun,
    testTinyBoards,
    testResultContract,
    testCompareCli,
    testImportGraph,
    testSpeedSlider,
    testGuiSmoke,
    testMinConflictsRandomStart,
    testMinConflictsGreedyStart,
    testMinConflictsSmallBoards,
    testMinConflictsFromBoard,
    testSearchAliases,
    testGreedyPlacement,
    testHillClimbing,
    testGeneticAlgorithm,
]


def main():
    print("Large N-Queens test suite")
    print("-" * 60)
    for test in TESTS:
        name = test.__name__
        begin = time.perf_counter()
        try:
            test()
        except AssertionError as failure:
            FAILED.append((name, failure))
            print("FAIL  %-32s %s" % (name, failure))
        except Exception as error:                 # a crash is also a failure
            FAILED.append((name, error))
            print("ERROR %-32s %s: %s" % (name, type(error).__name__, error))
            import traceback
            traceback.print_exc()
        else:
            PASSED.append(name)
            print("ok    %-32s %6.2fs" % (name, time.perf_counter() - begin))
    print("-" * 60)
    for note in SKIPPED:
        print("skipped: %s" % note)
    print("%d passed, %d failed, %d skipped" % (len(PASSED), len(FAILED), len(SKIPPED)))
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
