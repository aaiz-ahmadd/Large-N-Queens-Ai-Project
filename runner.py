"""
runner.py
---------
Run Large N-Queens: open the window, print a board, or run the whole
comparison.

Examples
    python runner.py                                      # the window, N = 8
    python runner.py -n 100 -a minconflicts --start greedy # window, autorun
    python runner.py -a known -n 12 -t                    # text board
    python runner.py -a minconflicts --start greedy -n 1000 -q
    python runner.py --list                               # list algorithms
    python runner.py --compare --sizes 8 16 32 64 128 --runs 20 --timeout 10 \
                     --seed 0 --csv results_small.csv

Run 'python runner.py -h' for all options.
"""

import argparse
import csv
import sys

import algorithms
from environment.util import formatCount, formatSeconds, formatTable, mean

DEFAULT_TIMEOUT = 60.0
TEXT_LIMIT = 60             # -t refuses to print a board bigger than this


def describe(result):
    """The statistics block printed by -q and shown next to a text board."""
    stats = result['stats']
    label = algorithms.configLabel(result['algorithm'], result['start'])
    lines = [
        "Board:          %d x %d" % (result['n'], result['n']),
        "Algorithm:      %s" % label,
        "Seed:           %s" % ('random' if result.get('seed') is None
                                else result['seed']),
        "Result:         %s" % _resultLine(result),
        "Time:           %s" % formatSeconds(result['time']),
        "Placements:     %s" % formatCount(stats['placements']),
        "Moves:          %s" % formatCount(stats['moves']),
        "Evaluations:    %s" % formatCount(stats['evaluations']),
        "Restarts:       %s" % formatCount(stats['restarts']),
    ]
    if result['conflictsLeft'] is not None:
        lines.append("Attacking pairs left: %d" % result['conflictsLeft'])
    return lines


def _resultLine(result):
    status = result['status']
    if status == 'solved':
        return "SOLVED"
    if status == 'timeout':
        return "TIMED OUT - %s" % result['message']
    if status == 'stopped':
        return "stopped"
    if status == 'invalid':
        return "INVALID - %s" % result['message']
    if status == 'error':
        return "ERROR - %s" % result['message']
    return "not solved - %s" % result['message']


# ----------------------------------------------------------------------
# The comparison
# ----------------------------------------------------------------------
def compare(sizes, runs, timeout, seed, csvPath=None, allSizes=False):
    """
    Run every configuration in algorithms.CONFIGS on every size, with seeds
    seed..seed+runs-1, and print one table. Means are taken over the
    SUCCESSFUL runs only ('-' when there were none), because the time of a
    run that hit the limit says more about the limit than about the algorithm.
    """
    rows = []
    records = []
    for n in sizes:
        for key, start in algorithms.CONFIGS:
            label = algorithms.configLabel(key, start)
            cap = algorithms.SIZE_CAPS.get(key)
            if cap is not None and n > cap and not allSizes:
                rows.append([n, label, "(skipped: above cap)", '-', '-', '-', '-', '-', '-'])
                continue
            # The formula baseline is deterministic, so one run is the honest
            # number; everything else is averaged over 'runs' seeds.
            attempts = 1 if key == 'known' else runs
            results = []
            for attempt in range(attempts):
                runSeed = seed + attempt
                result = algorithms.solve(key, n, start=start, seed=runSeed,
                                          timeout=timeout)
                results.append(result)
                records.append({
                    'n': n, 'config': label, 'run': attempt, 'seed': runSeed,
                    'status': result['status'],
                    'time': "%.6f" % result['time'],
                    'moves': result['stats']['moves'],
                    'placements': result['stats']['placements'],
                    'evaluations': result['stats']['evaluations'],
                    'restarts': result['stats']['restarts'],
                    'conflicts_left': ('' if result['conflictsLeft'] is None
                                       else result['conflictsLeft']),
                })
                print("  %5d  %-42s run %2d/%d  %-8s %8s"
                      % (n, label, attempt + 1, attempts, result['status'],
                         formatSeconds(result['time'])), file=sys.stderr)
            solved = [r for r in results if r['status'] == 'solved']
            rows.append([
                n, label,
                "%d/%d" % (len(solved), attempts),
                "%.0f%%" % (100.0 * len(solved) / attempts),
                formatSeconds(mean(r['time'] for r in solved)),
                formatCount(mean(r['stats']['moves'] for r in solved)),
                formatCount(mean(r['stats']['placements'] for r in solved)),
                formatCount(mean(r['stats']['evaluations'] for r in solved)),
                formatCount(mean(r['stats']['restarts'] for r in solved)),
            ])

    headers = ["N", "Configuration", "Solved", "Success %", "Mean time",
               "Mean moves", "Mean placements", "Mean evaluations",
               "Mean restarts"]
    print()
    print("Sizes %s, %d run(s) per configuration, seeds %d..%d, time limit %gs"
          % (', '.join(str(s) for s in sizes), runs, seed, seed + runs - 1, timeout))
    print("Means are over the successful runs only.")
    print()
    for line in formatTable(headers, rows, aligns='rlrrrrrrr'):
        print(line)

    if csvPath:
        fields = ['n', 'config', 'run', 'seed', 'status', 'time', 'moves',
                  'placements', 'evaluations', 'restarts', 'conflicts_left']
        with open(csvPath, 'w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        print("\n%d individual runs written to %s" % (len(records), csvPath))


# ----------------------------------------------------------------------
def listAlgorithms():
    rows = [[key, entry['label'], 'yes' if entry['takesStart'] else '-',
             algorithms.SIZE_CAPS.get(key, '-')]
            for key, entry in algorithms.REGISTRY.items()]
    for line in formatTable(["key", "algorithm", "takes --start", "--compare cap"],
                            rows, aligns='llrr'):
        print(line)
    print("\nStarts for --start: %s" % ', '.join(algorithms.STARTS))
    for key, entry in algorithms.REGISTRY.items():
        print("\n%-13s %s" % (key, entry['blurb']))


def runGui(args):
    """Open the window; fall back to text if Tk cannot give us one."""
    try:
        from environment.display import launch
    except Exception as exception:
        print("(could not load Tkinter: %s; showing text instead)" % exception)
        return runText(args, quiet=False)
    try:
        launch(algorithms.REGISTRY, algorithms.run, n=args.size,
               algorithm=args.algorithm, start=args.start, seed=args.seed,
               autorun=args.algorithm is not None, timeout=args.timeout)
    except Exception as exception:          # no display, e.g. over plain SSH
        print("(could not open a window: %s; showing text instead)" % exception)
        return runText(args, quiet=False)
    return 0


def runText(args, quiet):
    """Solve once and print the statistics, with the board if it is small."""
    key = args.algorithm or 'minconflicts'
    result = algorithms.solve(key, args.size, start=args.start, seed=args.seed,
                              timeout=args.timeout or DEFAULT_TIMEOUT)
    lines = describe(result)
    if quiet or result['status'] == 'error':
        print('\n'.join(lines))
    elif args.size > TEXT_LIMIT:
        print('\n'.join(lines))
        print("\n(the board is not printed: -t only draws boards up to N = %d)"
              % TEXT_LIMIT)
    else:
        from environment.display import TextDisplay
        TextDisplay().show(args.size, result['state'], lines)
    return 0 if result['status'] in ('solved', 'failure') else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Large N-Queens: min-conflicts local search, hill climbing "
                    "and a genetic algorithm, with random versus greedy starts.")
    parser.add_argument('-n', '--size', type=int, default=8,
                        help="board size N (default: 8)")
    parser.add_argument('-a', '--algorithm', default=None,
                        choices=sorted(algorithms.REGISTRY),
                        help="algorithm to run (default: open the window and wait)")
    parser.add_argument('--start', default='random', choices=list(algorithms.STARTS),
                        help="start state for min-conflicts (default: random)")
    parser.add_argument('-t', '--text', action='store_true',
                        help="text output instead of a window")
    parser.add_argument('-q', '--quiet', action='store_true',
                        help="only print statistics")
    parser.add_argument('--seed', type=int, default=None,
                        help="random seed (default: a different run every time)")
    parser.add_argument('--timeout', type=float, default=None,
                        help="give up after this many seconds (default: %g; in the "
                             "window it fills the time limit box, which otherwise "
                             "starts at 30)" % DEFAULT_TIMEOUT)
    parser.add_argument('--list', action='store_true',
                        help="list the algorithms and exit")
    parser.add_argument('--compare', action='store_true',
                        help="run every configuration on every size and print a table")
    parser.add_argument('--sizes', type=int, nargs='+',
                        default=[8, 16, 32, 64, 128],
                        help="board sizes for --compare")
    parser.add_argument('--runs', type=int, default=20,
                        help="runs per configuration for --compare (default: 20)")
    parser.add_argument('--csv', default=None,
                        help="write every individual --compare run to this file")
    parser.add_argument('--all-sizes', action='store_true',
                        help="ignore the per-algorithm size caps in --compare")
    args = parser.parse_args(argv)

    if args.list:
        listAlgorithms()
        return 0
    if args.size < 1 or args.size > 1000000:
        parser.error("N must be between 1 and 1000000")
    if args.compare:
        if args.runs < 1:
            parser.error("--runs must be at least 1")
        compare(sorted(set(args.sizes)), args.runs, args.timeout or DEFAULT_TIMEOUT,
                args.seed if args.seed is not None else 0,
                args.csv, args.all_sizes)
        return 0
    if args.quiet or args.text:
        return runText(args, args.quiet)
    return runGui(args)


if __name__ == '__main__':
    sys.exit(main())
