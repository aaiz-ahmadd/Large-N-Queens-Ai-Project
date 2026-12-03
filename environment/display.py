"""
display.py
----------
The Tkinter application (QueensApp) and a plain-text board display
(TextDisplay).

This module knows about the environment only. The algorithms are handed in by
the caller:

    launch(registry, runFunc, n=8, algorithm=None, start='random',
           seed=None, autorun=False)

where 'registry' is algorithms.REGISTRY (used for the dropdown and to know
which algorithms care about a start state) and 'runFunc' is algorithms.run
(called as runFunc(key, problem, start) on a worker thread). Everything the
window does by itself - Randomize, Clear, manual play, "Show known solution" -
uses board.py and problems.py only.

HOW THE LIVE VIEW WORKS
    A search at N = 1000 makes thousands of moves per second and Tk is not
    thread-safe, so the two are kept strictly apart:

      * the solver runs on a background daemon thread;
      * problem.report() calls the observer ON THAT THREAD. The observer only
        stores a reference to the live board and the step number, then sleeps
        for the speed delay and blocks while Pause is held (threading.Event),
        releasing exactly one report per press of Step;
      * the Tk main thread polls about 30 times a second with after(), copies
        the stored board and redraws only if the step number has changed.

    So at slow and medium speeds every single report is drawn, while at
    maximum speed on a big board the window shows a ~30 frames per second
    sample of the run - the counters and the final result stay exact, only the
    animation skips intermediate boards. Drawing itself is incremental: the
    squares are drawn once per geometry change and each frame only touches the
    queens that actually moved or changed colour.
"""

import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

from . import board
from .problems import SearchStopped, SearchTimeout, buildProblem
from .util import clamp, downsample

# Colours ---------------------------------------------------------------
BACKGROUND = '#20262b'
PANEL_TEXT = '#e9edf0'
DISABLED_TEXT = '#8f9aa2'     # readable, but clearly dimmer than PANEL_TEXT
FIELD = '#171c20'            # entry / drop-down / slider trough
BUTTON = '#39424a'
BUTTON_HOVER = '#4b5761'
BUTTON_OFF = '#2a3138'
LIGHT_SQUARE = '#efe3c3'
DARK_SQUARE = '#c19a6b'
PLAIN_SQUARE = '#e8dcbd'
BOARD_EDGE = '#8a7350'
SAFE_QUEEN = '#15703a'
ATTACKED_QUEEN = '#bc2b35'
HIGHLIGHT = '#f4c430'
ATTACK_LINE = '#d3545c'
GRAPH_LINE = '#4aa3df'
GRAPH_GRID = '#39424a'

# Geometry --------------------------------------------------------------
BOARD_MARGIN = 14           # pixels of empty space around the board
PANEL_WIDTH = 300
GRAPH_WIDTH = 280
GRAPH_HEIGHT = 120
CHECKERBOARD_LIMIT = 120    # above this the board gets a plain background
ATTACK_LINE_LIMIT = 40      # above this "show attack lines" is unavailable
GLYPH_MIN_CELL = 20         # cell size from which the queen glyph is drawn
DOT_MIN_CELL = 6            # cell size from which a circle is drawn
MAX_TRAIL_LINES = 20        # old -> new lines are only drawn for few changes
GRAPH_POINTS = 300          # the live graph is downsampled to this many points
POLL_MS = 33                # ~30 frames per second
PRESET_SIZES = (8, 16, 50, 100, 500, 1000)
MAX_N = 2000
SPEED_MAX_MS = 500          # slowest speed: 500 ms of sleep per step
SPEED_DEFAULT_MS = 120


def positionToMs(position):
    """Slider position 0 (slowest) .. 100 (fastest) -> sleep per step in ms.
    Squared, so the fast end of the slider has fine steps (100 = no sleep)."""
    return int(round(SPEED_MAX_MS * (1.0 - position / 100.0) ** 2))


def msToPosition(milliseconds):
    """The inverse of positionToMs (used to put the thumb in the right place)."""
    return 100.0 * (1.0 - (clamp(milliseconds, 0, SPEED_MAX_MS) / SPEED_MAX_MS) ** 0.5)


def _trim(value):
    """'30' rather than '30.0' in the time-limit box."""
    if value is None:
        return ''
    return str(int(value)) if float(value).is_integer() else str(value)


class QueensApp:
    """
    The Large N-Queens window: choose N, choose an algorithm, watch it work.

    registry  algorithms.REGISTRY - {key: {'label', 'takesStart', 'blurb'}}
    runFunc   algorithms.run(key, problem, start) -> result dict
    root      an existing Tk root (a new one is created when omitted, which is
              what launch() relies on and what the tests use)
    """

    def __init__(self, registry, runFunc, root=None, n=8, algorithm=None,
                 start='random', seed=None, timeout=30.0):
        self.registry = registry
        self.runFunc = runFunc
        self.root = root if root is not None else tk.Tk()
        # Pure-Python worker + default 5 ms switch interval => every Tk call can
        # wait 5 ms for the GIL.
        sys.setswitchinterval(0.0001)
        self.root.title("Large N-Queens")
        self.root.configure(bg=BACKGROUND)
        self.root.minsize(980, 740)
        self.root.geometry("1100x760")

        self.n = int(clamp(int(n), 1, MAX_N))
        self.state = [None] * self.n

        # --- live-run state shared with the worker thread ---------------
        self.problem = None
        self.worker = None
        self.running = False
        self.speedDelay = 0.0            # seconds of sleep per report
        self._resume = threading.Event()
        self._resume.set()
        self._stepOnce = False
        self._stopFlag = False
        self._latest = None              # the board the worker is mutating
        self._latestStep = -1
        self._drawnStep = -1
        self._results = queue.Queue()
        self._runStarted = 0.0
        self._pollInterval = POLL_MS

        # --- drawing caches ---------------------------------------------
        self.cell = 1.0
        self.originX = self.originY = 0.0
        self.boardSide = 1.0
        self.glyphKind = 'dot'
        self.queenItems = []
        self._shownRows = [None] * self.n
        self._shownAttacked = set()
        self._configureJob = None
        self.graphPoints = []
        self._lastResult = '-'
        self._lastElapsed = 0.0

        self._buildWidgets(algorithm, start, seed, timeout)
        self.root.bind('<Escape>', lambda event: self.onStop())
        self.root.protocol('WM_DELETE_WINDOW', self.onClose)
        self._rebuildBoard()
        self.root.after(self._pollInterval, self._poll)

    # ==================================================================
    # Widgets
    # ==================================================================
    def _buildWidgets(self, algorithm, start, seed, timeout):
        style = ttk.Style(self.root)
        # 'clam' is the one built-in theme that obeys our colours on every OS.
        style.theme_use('clam')
        style.configure('.', background=BACKGROUND, foreground=PANEL_TEXT,
                        fieldbackground=FIELD, bordercolor=GRAPH_GRID,
                        lightcolor=BUTTON, darkcolor=BUTTON, troughcolor=FIELD,
                        focuscolor=BACKGROUND, insertcolor=PANEL_TEXT,
                        selectbackground=BUTTON_HOVER, selectforeground=PANEL_TEXT)
        style.map('.', foreground=[('disabled', DISABLED_TEXT)])
        style.configure('TLabelframe', bordercolor=GRAPH_GRID)
        style.configure('TLabelframe.Label', background=BACKGROUND, foreground=PANEL_TEXT)
        style.configure('TButton', background=BUTTON, foreground=PANEL_TEXT,
                        padding=(6, 3), anchor='center')
        style.map('TButton',
                  background=[('disabled', BUTTON_OFF), ('pressed', BUTTON_HOVER),
                              ('active', BUTTON_HOVER)])
        for name in ('TEntry', 'TSpinbox', 'TCombobox'):
            style.configure(name, fieldbackground=FIELD, foreground=PANEL_TEXT,
                            arrowcolor=PANEL_TEXT, padding=2)
        style.map('TEntry', fieldbackground=[('disabled', BUTTON_OFF)])
        style.map('TSpinbox', fieldbackground=[('disabled', BUTTON_OFF)],
                  arrowcolor=[('disabled', DISABLED_TEXT)])
        style.map('TCombobox', fieldbackground=[('disabled', BUTTON_OFF), ('readonly', FIELD)],
                  foreground=[('disabled', DISABLED_TEXT), ('readonly', PANEL_TEXT)],
                  arrowcolor=[('disabled', DISABLED_TEXT)])
        style.configure('TScale', background=BUTTON_HOVER, troughcolor=FIELD, bordercolor=FIELD)
        style.map('TScale', background=[('disabled', BUTTON_OFF)])
        style.configure('TCheckbutton', background=BACKGROUND, foreground=PANEL_TEXT,
                        indicatorbackground=FIELD, indicatorforeground=PANEL_TEXT)
        style.map('TCheckbutton', indicatorbackground=[('selected', HIGHLIGHT)])
        style.configure('Status.TLabel', font=('Menlo', 10), foreground=PANEL_TEXT)
        style.configure('Message.TLabel', font=('Helvetica', 11), foreground=HIGHLIGHT)
        self.root.option_add('*TCombobox*Listbox.background', FIELD)
        self.root.option_add('*TCombobox*Listbox.foreground', PANEL_TEXT)
        self.root.option_add('*TCombobox*Listbox.selectBackground', BUTTON_HOVER)
        self.root.option_add('*TCombobox*Listbox.selectForeground', PANEL_TEXT)

        container = ttk.Frame(self.root, padding=5)
        container.pack(fill='both', expand=True)
        container.columnconfigure(0, weight=1)
        container.columnconfigure(1, minsize=PANEL_WIDTH, weight=0)
        container.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(container, bg=BACKGROUND, highlightthickness=0,
                                width=600, height=600)
        self.canvas.grid(row=0, column=0, sticky='nsew', padx=(0, 6))
        self.canvas.bind('<Configure>', self._onConfigure)
        self.canvas.bind('<Button-1>', self.onCanvasClick)

        panel = ttk.Frame(container)
        panel.grid(row=0, column=1, sticky='nsew')
        self._buildEnvironmentSection(panel)
        self._buildOptionsSection(panel, algorithm, start, seed, timeout)
        self._buildControlSection(panel)
        self._buildStatusSection(panel)

        self.message = ttk.Label(panel, text="", style='Message.TLabel',
                                 wraplength=PANEL_WIDTH - 20, justify='left')
        self.message.pack(fill='x', pady=(4, 0))

    def _buildEnvironmentSection(self, panel):
        frame = ttk.Labelframe(panel, text=" Environment ", padding=4)
        frame.pack(fill='x')

        row = ttk.Frame(frame)
        row.pack(fill='x')
        ttk.Label(row, text="N (1-%d):" % MAX_N).pack(side='left')
        self.sizeVar = tk.StringVar(value=str(self.n))
        self.sizeSpin = ttk.Spinbox(row, from_=1, to=MAX_N, width=7,
                                    textvariable=self.sizeVar,
                                    command=self._onSizeEntry)
        self.sizeSpin.pack(side='left', padx=6)
        self.sizeSpin.bind('<Return>', self._onSizeEntry)
        self.sizeSpin.bind('<FocusOut>', self._onSizeEntry)

        self.sliderVar = tk.DoubleVar(value=clamp(self.n, 4, 100))
        self.sizeSlider = ttk.Scale(frame, from_=4, to=100, orient='horizontal',
                                    variable=self.sliderVar)
        self.sizeSlider.pack(fill='x', pady=(4, 0))
        self.sizeSlider.bind('<ButtonRelease-1>', self._onSizeSlider)

        # Two rows of three: ttk buttons carry a lot of padding on macOS and
        # six in a row would make the whole panel half the window wide.
        presets = ttk.Frame(frame)
        presets.pack(fill='x', pady=(4, 0))
        self.presetButtons = []
        for index, size in enumerate(PRESET_SIZES):
            button = ttk.Button(presets, text=str(size), width=4,
                                command=lambda value=size: self.setSize(value))
            button.grid(row=index // 3, column=index % 3, padx=1, pady=1, sticky='ew')
            self.presetButtons.append(button)
        for column in range(3):
            presets.columnconfigure(column, weight=1)

    def _buildOptionsSection(self, panel, algorithm, start, seed, timeout):
        frame = ttk.Labelframe(panel, text=" Run options ", padding=4)
        frame.pack(fill='x', pady=(4, 0))

        frame.columnconfigure(1, weight=1)
        self.keys = list(self.registry)
        labels = [self.registry[key]['label'] for key in self.keys]
        ttk.Label(frame, text="Algorithm").grid(row=0, column=0, sticky='w')
        self.algorithmVar = tk.StringVar()
        self.algorithmBox = ttk.Combobox(frame, values=labels, state='readonly',
                                         width=20, textvariable=self.algorithmVar)
        self.algorithmBox.grid(row=0, column=1, sticky='ew', padx=(4, 0))
        chosen = algorithm if algorithm in self.registry else self.keys[0]
        self.algorithmVar.set(self.registry[chosen]['label'])
        self.algorithmBox.bind('<<ComboboxSelected>>', lambda event: self._syncStartBox())

        ttk.Label(frame, text="Start from").grid(row=1, column=0, sticky='w',
                                                 pady=(4, 0))
        self.startLabels = {'random': "Random board", 'greedy': "Greedy placement",
                            'board': "Current board"}
        self.startVar = tk.StringVar(value=self.startLabels.get(start, "Random board"))
        self.startBox = ttk.Combobox(frame, values=list(self.startLabels.values()),
                                     state='readonly', width=20,
                                     textvariable=self.startVar)
        self.startBox.grid(row=1, column=1, sticky='ew', padx=(4, 0), pady=(4, 0))

        entries = ttk.Frame(frame)
        entries.grid(row=2, column=0, columnspan=2, sticky='w', pady=(4, 0))
        ttk.Label(entries, text="Seed").grid(row=0, column=0, sticky='w')
        self.seedVar = tk.StringVar(value='' if seed is None else str(seed))
        self.seedEntry = ttk.Entry(entries, width=8, textvariable=self.seedVar)
        self.seedEntry.grid(row=0, column=1, padx=(4, 8))
        ttk.Label(entries, text="Limit (s)").grid(row=0, column=2, sticky='w')
        self.timeoutVar = tk.StringVar(value=_trim(timeout))
        self.timeoutEntry = ttk.Entry(entries, width=5, textvariable=self.timeoutVar)
        self.timeoutEntry.grid(row=0, column=3, padx=(4, 0))
        self._syncStartBox()

    def _buildControlSection(self, panel):
        frame = ttk.Labelframe(panel, text=" Live controls ", padding=4)
        frame.pack(fill='x', pady=(4, 0))

        buttons = ttk.Frame(frame)
        buttons.pack(fill='x')
        for column in range(3):
            buttons.columnconfigure(column, weight=1)
        self.solveButton = ttk.Button(buttons, text="Solve", width=6,
                                      command=self.onSolve)
        self.stopButton = ttk.Button(buttons, text="Stop", width=6,
                                     command=self.onStop, state='disabled')
        self.pauseButton = ttk.Button(buttons, text="Pause", width=6,
                                      command=self.onPauseResume, state='disabled')
        self.stepButton = ttk.Button(buttons, text="Step", width=6,
                                     command=self.onStep, state='disabled')
        self.randomButton = ttk.Button(buttons, text="Randomize", width=6,
                                       command=self.onRandomize)
        self.clearButton = ttk.Button(buttons, text="Clear", width=6,
                                      command=self.onClear)
        for index, button in enumerate((self.solveButton, self.stopButton,
                                        self.pauseButton, self.stepButton,
                                        self.randomButton, self.clearButton)):
            button.grid(row=index // 3, column=index % 3, padx=1, pady=1, sticky='ew')
        self.knownButton = ttk.Button(frame, text="Show known solution",
                                      command=self.onShowKnown)
        self.knownButton.pack(fill='x', pady=(2, 0))

        self.speedVar = tk.DoubleVar(value=float(SPEED_DEFAULT_MS))   # sleep per step, ms
        self.speedPos = tk.DoubleVar(value=msToPosition(SPEED_DEFAULT_MS))  # the thumb
        speedRow = ttk.Frame(frame)
        speedRow.pack(fill='x', pady=(4, 0))
        ttk.Label(speedRow, text="Speed").pack(side='left')
        self.speedLabel = ttk.Label(speedRow, text="", width=12, anchor='e')
        self.speedLabel.pack(side='right')
        self.speedSlider = ttk.Scale(frame, from_=0, to=100, orient='horizontal',
                                     variable=self.speedPos,
                                     command=self._onSpeedSlider)
        self.speedSlider.bind('<Button-1>', self._onSpeedClick)
        self.speedSlider.pack(fill='x')
        self._onSpeed(None)

        self.showAttacks = tk.BooleanVar(value=False)
        self.attackCheck = ttk.Checkbutton(
            frame, text="Attack lines (N <= %d)" % ATTACK_LINE_LIMIT,
            variable=self.showAttacks, command=self._refreshBoard)
        self.attackCheck.pack(anchor='w', pady=(2, 0))

    def _buildStatusSection(self, panel):
        frame = ttk.Labelframe(panel, text=" Status ", padding=4)
        frame.pack(fill='x', pady=(4, 0))
        self.statusLabel = ttk.Label(frame, text="", style='Status.TLabel',
                                     justify='left', anchor='nw')
        self.statusLabel.pack(fill='x')
        self.graph = tk.Canvas(frame, width=GRAPH_WIDTH, height=GRAPH_HEIGHT,
                               bg=FIELD, highlightthickness=1,
                               highlightbackground=GRAPH_GRID)
        self.graph.pack(pady=(4, 0))

    # ==================================================================
    # The board: geometry and drawing
    # ==================================================================
    def _onConfigure(self, event=None):
        """Redraw after a resize, but not once per pixel of a window drag."""
        if self._configureJob is not None:
            self.root.after_cancel(self._configureJob)
        self._configureJob = self.root.after(60, self._redrawAll)

    def _measure(self):
        width = max(self.canvas.winfo_width(), 50)
        height = max(self.canvas.winfo_height(), 50)
        side = max(40, min(width, height) - 2 * BOARD_MARGIN)
        self.cell = side / self.n
        self.originX = (width - side) / 2.0
        self.originY = (height - side) / 2.0
        self.boardSide = side
        if self.cell >= GLYPH_MIN_CELL:
            self.glyphKind = 'glyph'
        elif self.cell >= DOT_MIN_CELL:
            self.glyphKind = 'circle'
        else:
            self.glyphKind = 'dot'

    def _squareCentre(self, col, row):
        return (self.originX + (col + 0.5) * self.cell,
                self.originY + (row + 0.5) * self.cell)

    def _redrawAll(self):
        """Full redraw: geometry changed, or N changed."""
        self._configureJob = None
        self._measure()
        self.canvas.delete('all')
        self._drawSquares()
        self._buildQueenLayer()
        self._shownRows = [None] * self.n
        self._shownAttacked = set()
        self._refreshBoard(highlight=False)

    def _drawSquares(self):
        """
        The static background. Drawn once per geometry change and never
        touched again, which is what keeps the per-frame cost down.
        """
        canvas = self.canvas
        x0, y0 = self.originX, self.originY
        side = self.boardSide
        if self.n <= CHECKERBOARD_LIMIT:
            canvas.create_rectangle(x0, y0, x0 + side, y0 + side,
                                    fill=LIGHT_SQUARE, outline='', tags='bg')
            cell = self.cell
            for row in range(self.n):
                top = y0 + row * cell
                for col in range(row % 2, self.n, 2):
                    left = x0 + col * cell
                    canvas.create_rectangle(left, top, left + cell, top + cell,
                                            fill=DARK_SQUARE, outline='', tags='bg')
        else:
            canvas.create_rectangle(x0, y0, x0 + side, y0 + side,
                                    fill=PLAIN_SQUARE, outline='', tags='bg')
        canvas.create_rectangle(x0, y0, x0 + side, y0 + side,
                                outline=BOARD_EDGE, width=2, tags='bg')

    def _buildQueenLayer(self):
        """
        One canvas item per column, reused for the whole run: moving a queen is
        then a coords() call instead of deleting and creating an item, and a
        frame only touches the queens that changed.
        """
        canvas = self.canvas
        cell = self.cell
        self.queenItems = []
        if self.glyphKind == 'glyph':
            font = ('Helvetica', max(8, int(cell * 0.70)))
            for _ in range(self.n):
                self.queenItems.append(canvas.create_text(
                    -50, -50, text='♛', font=font, fill=SAFE_QUEEN,
                    state='hidden', tags='queen'))
        else:
            for _ in range(self.n):
                self.queenItems.append(canvas.create_oval(
                    -50, -50, -40, -40, fill=SAFE_QUEEN, outline='',
                    state='hidden', tags='queen'))

    def _queenRadius(self):
        if self.glyphKind == 'circle':
            return max(2.0, self.cell * 0.36)
        return max(1.0, min(1.5, self.cell * 0.5))      # 2-3 px dots

    def _placeQueen(self, col, row, attacked):
        item = self.queenItems[col]
        if row is None:
            self.canvas.itemconfigure(item, state='hidden')
            return
        colour = ATTACKED_QUEEN if col in attacked else SAFE_QUEEN
        x, y = self._squareCentre(col, row)
        if self.glyphKind == 'glyph':
            self.canvas.coords(item, x, y)
        else:
            radius = self._queenRadius()
            self.canvas.coords(item, x - radius, y - radius, x + radius, y + radius)
        self.canvas.itemconfigure(item, state='normal', fill=colour)

    def _colourQueen(self, col, attacked):
        if self._shownRows[col] is None and self.state[col] is None:
            return
        colour = ATTACKED_QUEEN if col in attacked else SAFE_QUEEN
        self.canvas.itemconfigure(self.queenItems[col], fill=colour)

    def _refreshBoard(self, step=None, highlight=True):
        """
        Draw the current self.state. Only the queens that moved get new
        coordinates and only the queens whose attacked/safe status flipped get
        a new colour, so a frame costs O(changes) canvas calls plus one O(N)
        pass to find out what changed.
        """
        if not self.queenItems or len(self.queenItems) != self.n:
            self._redrawAll()
            return
        state = self.state
        shown = self._shownRows
        changed = [col for col in range(self.n) if state[col] != shown[col]]
        attacked = board.attackedColumns(state)
        canvas = self.canvas
        canvas.delete('ring')
        canvas.delete('trail')

        for col in changed:
            self._placeQueen(col, state[col], attacked)
        changedSet = set(changed)
        for col in (attacked ^ self._shownAttacked) - changedSet:
            self._colourQueen(col, attacked)

        if highlight and changed and len(changed) < self.n:
            self._drawHighlights(changed, shown, state)
        self._drawAttackLines(state)

        self._shownRows = list(state)
        self._shownAttacked = attacked
        self._updateStatus()
        if step is not None:
            self._recordGraphPoint(step, board.attackingPairs(state))
            self._drawGraph()

    def _drawHighlights(self, changed, previous, state):
        """A yellow ring on every queen that just moved, and - when only a
        handful moved - a line from where it was to where it went."""
        canvas = self.canvas
        radius = max(3.0, self.cell * 0.45)
        width = 1 if self.cell < 10 else 2
        for col in changed:
            row = state[col]
            if row is None:
                continue
            x, y = self._squareCentre(col, row)
            canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                               outline=HIGHLIGHT, width=width, tags='ring')
        if len(changed) <= MAX_TRAIL_LINES:
            for col in changed:
                row, old = state[col], previous[col]
                if row is None or old is None:
                    continue
                x1, y1 = self._squareCentre(col, old)
                x2, y2 = self._squareCentre(col, row)
                canvas.create_line(x1, y1, x2, y2, fill=HIGHLIGHT, width=width,
                                   tags='trail')

    def _drawAttackLines(self, state):
        """Join every attacking pair of queens (small boards only)."""
        self.canvas.delete('attack')
        if not self.showAttacks.get() or self.n > ATTACK_LINE_LIMIT:
            return
        for col in range(self.n):
            row = state[col]
            if row is None:
                continue
            for other in range(col + 1, self.n):
                otherRow = state[other]
                if otherRow is None:
                    continue
                if otherRow == row or abs(otherRow - row) == other - col:
                    x1, y1 = self._squareCentre(col, row)
                    x2, y2 = self._squareCentre(other, otherRow)
                    self.canvas.create_line(x1, y1, x2, y2, fill=ATTACK_LINE,
                                            width=1, tags='attack')
        self.canvas.tag_lower('attack', 'queen')

    # ==================================================================
    # Status panel and graph
    # ==================================================================
    def _updateStatus(self, final=None):
        placed = board.placedCount(self.state)
        pairs = board.attackingPairs(self.state)
        problem = self.problem
        stats = problem.stats() if problem is not None else None
        phase = problem.phase if problem is not None else 'idle'
        if self.running:
            elapsed = time.perf_counter() - self._runStarted
            if self.problem is not None:
                elapsed -= self.problem.excused
        else:
            elapsed = self._lastElapsed
        lines = [
            "N               %d" % self.n,
            "Queens placed   %d / %d" % (placed, self.n),
            "Attacking pairs %d" % pairs,
            "Phase           %s" % phase,
            "Steps           %d (%d placed, %d moved)"
            % ((stats['steps'], stats['placements'], stats['moves']) if stats
               else (0, 0, 0)),
            "Elapsed         %.3f s" % elapsed,
            "Result          %s" % (final if final is not None else
                                    ("running..." if self.running else self._lastResult)),
        ]
        self.statusLabel.configure(text='\n'.join(lines))

    def _recordGraphPoint(self, step, pairs):
        self.graphPoints.append((step, pairs))
        if len(self.graphPoints) > 2 * GRAPH_POINTS:
            self.graphPoints = downsample(self.graphPoints, GRAPH_POINTS)

    def _drawGraph(self):
        graph = self.graph
        graph.delete('all')
        points = downsample(self.graphPoints, GRAPH_POINTS)
        if len(points) < 2:
            return
        width, height = GRAPH_WIDTH, GRAPH_HEIGHT
        pad = 4
        maxStep = max(1, points[-1][0])
        maxPairs = max(1, max(pairs for _, pairs in points))
        scaleX = (width - 2 * pad) / maxStep
        scaleY = (height - 2 * pad) / maxPairs
        graph.create_line(pad, height - pad, width - pad, height - pad,
                          fill=GRAPH_GRID)
        coordinates = []
        for step, pairs in points:
            coordinates.append(pad + step * scaleX)
            coordinates.append(height - pad - pairs * scaleY)
        graph.create_line(*coordinates, fill=GRAPH_LINE, width=1)
        graph.create_text(pad + 2, pad + 6, anchor='w', fill=DISABLED_TEXT,
                          font=('Menlo', 8),
                          text="attacking pairs vs step (max %d)" % maxPairs)

    # ==================================================================
    # Changing N
    # ==================================================================
    def setSize(self, n, syncWidgets=True):
        """Switch to an empty n x n board. Refuses to run while a search is on."""
        if self.running:
            self._setMessage("stop the run before changing N")
            return False
        try:
            n = int(n)
        except (TypeError, ValueError):
            self._setMessage("N must be a whole number")
            self._syncSizeWidgets()
            return False
        if not 1 <= n <= MAX_N:
            self._setMessage("N must be between 1 and %d" % MAX_N)
            self._syncSizeWidgets()
            return False
        self.n = n
        self.state = [None] * n
        self.problem = None
        self.graphPoints = []
        self._lastResult = '-'
        self._lastElapsed = 0.0
        self._setMessage("no solution exists for N=2 and N=3" if n in (2, 3) else "")
        if syncWidgets:
            self._syncSizeWidgets()
        self._rebuildBoard()
        return True

    def _syncSizeWidgets(self):
        self.sizeVar.set(str(self.n))
        self.sliderVar.set(clamp(self.n, 4, 100))

    def _rebuildBoard(self):
        self._lastResult = getattr(self, '_lastResult', '-')
        self._lastElapsed = getattr(self, '_lastElapsed', 0.0)
        self.graph.delete('all')
        self._redrawAll()

    def _onSizeEntry(self, event=None):
        text = self.sizeVar.get().strip()
        if text == str(self.n):
            return
        self.setSize(text)

    def _onSizeSlider(self, event=None):
        value = int(round(self.sliderVar.get()))
        if value != self.n:
            self.setSize(value)

    # ==================================================================
    # Buttons
    # ==================================================================
    def _onSpeedSlider(self, value):
        """The thumb moved: turn its position into a sleep time."""
        self.speedVar.set(positionToMs(float(value)))
        self._showSpeed()

    def _onSpeedClick(self, event):
        """A click on the bar jumps the thumb there (ttk would only nudge it by
        one step); a click on the thumb itself is left alone so it can be dragged."""
        if 'slider' in self.speedSlider.identify(event.x, event.y):
            return None
        width = max(1, self.speedSlider.winfo_width())
        self.speedPos.set(clamp(100.0 * event.x / width, 0.0, 100.0))
        self._onSpeedSlider(self.speedPos.get())
        return 'break'

    def _onSpeed(self, _value=None):
        """Apply speedVar (milliseconds) and move the thumb to match it."""
        self._showSpeed()
        position = msToPosition(self.speedVar.get())
        if abs(self.speedPos.get() - position) > 0.01:
            self.speedPos.set(position)

    def _showSpeed(self):
        milliseconds = int(round(self.speedVar.get()))
        self.speedDelay = milliseconds / 1000.0
        self.speedLabel.configure(text="max" if milliseconds == 0
                                  else "%d ms/step" % milliseconds)

    def _syncStartBox(self):
        key = self.selectedAlgorithm()
        takesStart = self.registry[key]['takesStart']
        self.startBox.configure(state='readonly' if takesStart else 'disabled')

    def selectedAlgorithm(self):
        """The key of the algorithm chosen in the dropdown."""
        label = self.algorithmVar.get()
        for key in self.keys:
            if self.registry[key]['label'] == label:
                return key
        return self.keys[0]

    def selectedStart(self):
        """'random', 'greedy' or 'board'."""
        label = self.startVar.get()
        for key, text in self.startLabels.items():
            if text == label:
                return key
        return 'random'

    def onRandomize(self):
        if self.running:
            return
        self.state = board.randomState(self.n)
        self.problem = None
        self.graphPoints = []
        self._lastResult = '-'
        self._lastElapsed = 0.0
        self._setMessage("")
        self._refreshBoard(highlight=False)

    def onClear(self):
        if self.running:
            return
        self.state = [None] * self.n
        self.problem = None
        self.graphPoints = []
        self._lastResult = '-'
        self._lastElapsed = 0.0
        self._setMessage("")
        self._refreshBoard(highlight=False)

    def onCanvasClick(self, event):
        """Manual play: click a square to place or remove that column's queen."""
        if self.running:
            return
        col = int((event.x - self.originX) // self.cell)
        row = int((event.y - self.originY) // self.cell)
        if not (0 <= col < self.n and 0 <= row < self.n):
            return
        self.state[col] = None if self.state[col] == row else row
        self._setMessage("")
        self._refreshBoard(highlight=False)

    def onShowKnown(self):
        """
        Animate the closed-form solution. Uses board.explicitSolution and
        problem.replayPlacements - no algorithm involved.
        """
        if self.running:
            return
        solution = board.explicitSolution(self.n)
        if solution is None:
            self._setMessage("no solution exists for N=2 and N=3")
            return
        timeout = self._readTimeout()
        if timeout is False:
            return
        problem = buildProblem(self.n, timeout=timeout, observer=self._observer)
        problem.setPhase("Known solution (formula)")
        self._beginRun(problem, self._knownJob(solution))

    def onSolve(self):
        """Start the chosen algorithm on a worker thread."""
        if self.running:
            return
        key = self.selectedAlgorithm()
        start = self.selectedStart() if self.registry[key]['takesStart'] else None
        if self.n in (2, 3):
            self._setMessage("no solution exists for N=2 and N=3")
            return
        seed = self._readSeed()
        if seed is False:
            return
        timeout = self._readTimeout()
        if timeout is False:
            return
        initial = list(self.state) if start == 'board' else None
        if start == 'board' and board.placedCount(self.state) == 0:
            self._setMessage("the board is empty; 'Current board' will be filled "
                             "in at random")
        problem = buildProblem(self.n, seed=seed, initial=initial,
                               timeout=timeout, observer=self._observer)
        self._beginRun(problem, lambda: self.runFunc(key, problem, start))

    def onStop(self):
        if not self.running:
            return
        self._stopFlag = True
        self._resume.set()
        if self.problem is not None:
            self.problem.requestStop()
        self.stopButton.configure(state='disabled')

    def onPauseResume(self):
        if not self.running:
            return
        if self._resume.is_set():
            self._resume.clear()
            self.pauseButton.configure(text="Resume")
            self.stepButton.configure(state='normal')
        else:
            self._resume.set()
            self.pauseButton.configure(text="Pause")
            self.stepButton.configure(state='disabled')

    def onStep(self):
        """While paused: let exactly one report through."""
        if self.running and not self._resume.is_set():
            self._stepOnce = True

    def onClose(self):
        """Stop the worker before the window (and its canvas) disappear."""
        self._stopFlag = True
        self._resume.set()
        if self.problem is not None:
            self.problem.requestStop()
        worker = self.worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=1.0)
        self.running = False
        self.root.destroy()

    # ==================================================================
    # Reading the entry boxes
    # ==================================================================
    def _readSeed(self):
        text = self.seedVar.get().strip()
        if not text:
            return None
        try:
            return int(text)
        except ValueError:
            self._setMessage("the seed must be a whole number (or blank)")
            return False

    def _readTimeout(self):
        text = self.timeoutVar.get().strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            self._setMessage("the time limit must be a number of seconds")
            return False
        if value <= 0:
            self._setMessage("the time limit must be positive")
            return False
        return value

    def _setMessage(self, text):
        self.message.configure(text=text)

    # ==================================================================
    # Running: the worker thread and the polling loop
    # ==================================================================
    def _knownJob(self, solution):
        """A job with the same result shape as algorithms.run, for 'known'."""
        def job():
            problem = self.problem
            begin = time.perf_counter()
            status, message = 'solved', "known solution (no search)"
            try:
                problem.replayPlacements(solution)
            except SearchStopped:
                status, message = 'stopped', "stopped"
            except SearchTimeout:
                status, message = 'timeout', "time limit reached"
            state = list(solution) if status == 'solved' else problem.lastState
            return {
                'algorithm': 'known', 'start': None, 'n': problem.n,
                'status': status, 'state': None if state is None else list(state),
                'time': time.perf_counter() - begin, 'message': message,
                'stats': problem.stats(),
                'conflictsLeft': 0 if status == 'solved' else None,
            }
        return job

    def _beginRun(self, problem, job):
        self.problem = problem
        self.state = [None] * self.n
        self.graphPoints = []
        self._latest = None
        self._latestStep = -1
        self._drawnStep = -1
        self._stopFlag = False
        self._stepOnce = False
        self._resume.set()
        self._lastResult = '-'
        self._lastElapsed = 0.0
        self._setMessage("")
        self.running = True
        self._runStarted = time.perf_counter()
        self._setWidgetState(running=True)
        self._refreshBoard(highlight=False)
        self.worker = threading.Thread(target=self._work, args=(job,), daemon=True)
        self.worker.start()

    def _work(self, job):
        """The worker thread: run the job, hand the result to the main thread."""
        try:
            result = job()
        except BaseException as exception:            # never lose the thread
            result = {'algorithm': '?', 'start': None, 'n': self.n,
                      'status': 'error', 'state': None, 'time': 0.0,
                      'message': "%s: %s" % (type(exception).__name__, exception),
                      'stats': self.problem.stats() if self.problem else {},
                      'conflictsLeft': None}
        self._results.put(result)

    def _observer(self, state, step):
        """
        Called from the worker thread after every placement/move. Does as
        little as possible: remember the board, then obey Pause/Step and the
        speed slider. No Tk call ever happens here.
        """
        self._latest = state
        self._latestStep = step
        begin = time.perf_counter()
        stepped = False
        while not self._resume.is_set():
            if self._stepOnce:
                self._stepOnce = False
                stepped = True
                break
            if self._stopFlag:
                return
            time.sleep(0.015)
        if not stepped:
            delay = self.speedDelay
            if delay > 0:
                time.sleep(delay)
        # None of that was the algorithm thinking, so it does not count against
        # the time limit.
        problem = self.problem
        if problem is not None:
            problem.extendDeadline(time.perf_counter() - begin)

    def _poll(self):
        """
        The main thread's 30 frames per second: copy the worker's board if it
        has moved on, redraw, and pick up the result when the run ends.
        """
        step = self._latestStep
        latest = self._latest
        if latest is not None and step != self._drawnStep:
            snapshot = list(latest)
            if len(snapshot) == self.n:
                self._drawnStep = step
                self.state = snapshot
                begin = time.perf_counter()
                self._refreshBoard(step)
                # Keep the window responsive on big boards: never spend more
                # than about two thirds of the frame budget drawing.
                drawMs = (time.perf_counter() - begin) * 1000.0
                self._pollInterval = int(clamp(drawMs * 1.5, POLL_MS, 250))
        elif self.running:
            self._updateStatus()

        try:
            result = self._results.get_nowait()
        except queue.Empty:
            result = None
        if result is not None:
            self._finish(result)
        self.root.after(self._pollInterval if self.running else 100, self._poll)

    def _finish(self, result):
        """A run has ended: show its final board, result line and message."""
        self.running = False
        self._pollInterval = POLL_MS
        self._lastElapsed = result.get('time', 0.0)
        status = result.get('status')
        words = {'solved': "SOLVED", 'failure': "not solved",
                 'timeout': "TIMED OUT", 'stopped': "stopped",
                 'invalid': "INVALID board returned", 'error': "ERROR"}
        self._lastResult = words.get(status, str(status))
        state = result.get('state')
        if state is not None and len(state) == self.n:
            self.state = list(state)
        stats = result.get('stats') or {}
        if status == 'solved':
            self._setMessage("Solved in %.3f s (%d placements, %d moves)."
                             % (result.get('time', 0.0), stats.get('placements', 0),
                                stats.get('moves', 0)))
        elif status in ('failure', 'invalid', 'timeout'):
            reason = result.get('message') or ''
            self._setMessage("not solved within the limits - %s" % reason)
        elif status == 'error':
            self._setMessage("error: %s" % result.get('message', ''))
        else:
            self._setMessage(result.get('message', ''))
        self._setWidgetState(running=False)
        self._latest = None
        self._refreshBoard(highlight=False)
        self._drawGraph()
        self._updateStatus(final=self._lastResult)

    def _setWidgetState(self, running):
        live = 'normal' if running else 'disabled'
        idle = 'disabled' if running else 'normal'
        self.stopButton.configure(state=live)
        self.pauseButton.configure(state=live, text="Pause")
        self.stepButton.configure(state='disabled')
        for widget in (self.solveButton, self.randomButton, self.clearButton,
                       self.knownButton, self.sizeSpin, self.sizeSlider,
                       self.seedEntry, self.timeoutEntry):
            widget.configure(state=idle)
        for button in self.presetButtons:
            button.configure(state=idle)
        self.algorithmBox.configure(state='disabled' if running else 'readonly')
        if running:
            self.startBox.configure(state='disabled')
        else:
            self._syncStartBox()


def launch(registry, runFunc, n=8, algorithm=None, start='random', seed=None,
           autorun=False, timeout=None):
    """
    Open the window and run the Tk main loop. 'autorun' presses Solve for you
    once the window is on screen, which is what 'runner.py -a ... -n ...' does.
    'timeout' fills the time-limit box (None keeps the window's own default).
    """
    app = QueensApp(registry, runFunc, n=n, algorithm=algorithm, start=start,
                    seed=seed, **({} if timeout is None else {'timeout': timeout}))
    if autorun:
        app.root.after(500, app.onSolve)
    app.root.mainloop()
    return app


class TextDisplay:
    """The board as text, for small N and for machines without a display."""

    def show(self, n, state, statsLines):
        print()
        print("Large N-Queens  (N = %d)" % n)
        if state is not None:
            print(board.toText(state, n))
            print("Legend: Q safe queen   X attacked queen   . empty")
        for line in statsLines:
            print(line)
