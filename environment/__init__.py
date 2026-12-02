"""
environment
-----------
The N-Queens world: everything the algorithms reason ABOUT, and nothing that
does any reasoning itself.

    util.py      small containers, numeric helpers and output formatting
    board.py     state representation, scoring, random states, toText and the
                 closed-form "known" solution used as a test oracle
    problems.py  the formal problem formulation plus the run-time
                 instrumentation (counters, timeout, stop, observer)
    display.py   the Tkinter application and a plain-text board display

No module in this package imports search.py, heuristics.py or algorithms.py,
so a new algorithm can be added to the project root without touching the
environment. tests.py checks that this stays true.
"""
