import numpy as np

# move types, in the order of MOVE_PROBS
MOVES = ("stay", "grow", "prune", "change")
MOVE_CODE = {name: i for i, name in enumerate(MOVES)}

# outcome of each move
STAY = 0            # no valid move
BARRED = 1          # invalid split or impossible reverse move
SCREENED_OUT = 2    # rejected by the surrogate
INADMISSIBLE = 3    # a leaf would be too small
PROPOSED = 4        # passed to the accept/reject step
APPLIED = 5         # applied within a HINTS sweep
OUTCOMES = ("stay", "barred", "screened_out", "inadmissible", "proposed",
            "applied")

# outcome for each _stay() reason
STAY_OUTCOME = {None: STAY, 'n_barred': BARRED, 'n_screened_out': SCREENED_OUT,
                'n_inadmissible': INADMISSIBLE}


# one row for each move considered
class MoveLog:
    __slots__ = ('call', 'move', 'node', 'rows', 'subset', 'dsurr', 'outcome',
                 'call_id', 'call_outcome')

    def __init__(self):
        self.clear()

    def clear(self):
        self.call = []
        self.move = []
        self.node = []
        self.rows = []
        self.subset = []
        self.dsurr = []
        self.outcome = []
        self.call_id = []
        self.call_outcome = []

    def __len__(self):
        return len(self.move)

    def record(self, call, move, node, rows, subset, dsurr, outcome):
        self.call.append(call)
        self.move.append(move)
        self.node.append(node)
        self.rows.append(rows)
        self.subset.append(subset)
        self.dsurr.append(dsurr)
        self.outcome.append(outcome)

    def end_call(self, call, outcome):
        self.call_id.append(call)
        self.call_outcome.append(outcome)

    def arrays(self):
        return {
            'call': np.asarray(self.call, dtype=np.int64),
            'move': np.asarray(self.move, dtype=np.int8),
            'node': np.asarray(self.node, dtype=np.int64),
            'rows': np.asarray(self.rows, dtype=np.int64),
            'subset': np.asarray(self.subset, dtype=np.int64),
            'dsurr': np.asarray(self.dsurr, dtype=np.float64),
            'outcome': np.asarray(self.outcome, dtype=np.int8),
            'call_id': np.asarray(self.call_id, dtype=np.int64),
            'call_outcome': np.asarray(self.call_outcome, dtype=np.int8),
        }

    def flush(self):
        out = self.arrays()
        self.clear()
        return out

    # move types against outcomes
    def counts(self):
        table = np.zeros((len(MOVES), len(OUTCOMES)), dtype=np.int64)
        if not self.move:
            return table
        flat = np.bincount(
            np.asarray(self.move, dtype=np.int64) * len(OUTCOMES)
            + np.asarray(self.outcome, dtype=np.int64),
            minlength=table.size)
        return flat.reshape(table.shape)

    def format_counts(self):
        table = self.counts()
        head = "%-9s" % "move" + "".join("%14s" % o for o in OUTCOMES) + "%14s" % "total"
        lines = [head, "-" * len(head)]
        for i, name in enumerate(MOVES):
            lines.append("%-9s" % name
                         + "".join("%14d" % c for c in table[i])
                         + "%14d" % table[i].sum())
        lines.append("%-9s" % "total"
                     + "".join("%14d" % c for c in table.sum(axis=0))
                     + "%14d" % table.sum())
        return "\n".join(lines)
