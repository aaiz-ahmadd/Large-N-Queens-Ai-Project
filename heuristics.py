"""
heuristics.py
-------------
The evaluation functions the algorithms minimise.

In a classical search a heuristic estimates the remaining cost to a goal. In
local search the same signature is used for the *objective*: a number that is
0 exactly at a solution and that the search tries to push down. N-Queens has
one obvious objective, so this file is short - it exists so that the choice is
named and swappable instead of hidden inside the algorithms.
"""

from environment import board


def nullHeuristic(state, problem=None):
    """
    The trivial objective: it knows nothing, so it always says 0.

    Minimising it turns every algorithm into a blind random walk, which is a
    useful sanity check: it shows how much of the work is being done by the
    objective rather than by the search strategy.
    """
    return 0


def attackingPairsHeuristic(state, problem=None):
    """
    The objective actually used: the number of pairs of queens that attack
    each other (board.attackingPairs, O(N)).

    It is 0 only on a solution, it drops by a known amount for every candidate
    move, and - crucially for min-conflicts - the contribution of a single
    queen can be recomputed in O(1) from row/diagonal counters, which is what
    the data structures in search.py exploit. Its weakness is the usual one
    for local search: it is full of plateaus (many different boards share the
    same number of conflicts) and local minima.
    """
    return board.attackingPairs(state)
