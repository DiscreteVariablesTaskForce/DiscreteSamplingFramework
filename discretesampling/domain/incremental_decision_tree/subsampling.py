import numpy as np

from discretesampling.domain.incremental_decision_tree.problem import RowReads


# number of blocks for m rows
def block_count(m, ss_prop, min_data):
    subset_size = max(int(min_data), int(m * ss_prop), 1)
    return max(1, m // subset_size)


# rows of several leaves, and the position of each row's leaf
def grouped_rows(leaf_rows):
    rows = np.concatenate(leaf_rows) if len(leaf_rows) != 1 else leaf_rows[0]
    return rows, np.repeat(np.arange(len(leaf_rows)), [len(a) for a in leaf_rows])


# equal=True: equal-size blocks in a random order, equal=False: a random label for each row
def draw_block_labels(labels, rows, num_blocks, rng, equal=True):
    if equal:
        shuffled = rng.nprng.permutation(rows)
        cut = np.arange(len(rows)) * num_blocks // max(len(rows), 1)
        labels[shuffled] = rng.nprng.permutation(num_blocks)[cut]
    else:
        labels[rows] = rng.nprng.integers(0, num_blocks, size=len(rows))


class RowBlocks:
    def __init__(self, n_rows, equal=True, reads=None):
        self.labels = np.zeros(n_rows, dtype=np.intp)
        self.equal = bool(equal)
        self.reads = RowReads() if reads is None else reads

    def draw(self, rows, num_blocks, rng):
        draw_block_labels(self.labels, rows, num_blocks, rng, self.equal)
        self.reads.n += len(rows)

    def block_rows(self, leaf_rows, j):
        # every row's block label is read
        self.reads.n += sum(map(len, leaf_rows))
        return grouped_rows([rows[self.labels[rows] == j] for rows in leaf_rows])


# rows of one block only, without labelling the rest
def sample_partition_block(m, leaf_rows, rng, ss_prop, min_data):
    lengths = [len(a) for a in leaf_rows]
    n = sum(lengths)
    if n == 0 or m <= 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    num_blocks = block_count(m, ss_prop, min_data)
    if num_blocks == 1:
        return grouped_rows(leaf_rows)
    h = int(rng.nprng.binomial(n, 1.0 / num_blocks))
    if h == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    # positions, so that each row's leaf is known
    idx = rng.nprng.choice(n, size=h, replace=False, shuffle=False)
    rows = np.concatenate(leaf_rows) if len(leaf_rows) != 1 else leaf_rows[0]
    return rows[idx], np.searchsorted(np.cumsum(lengths), idx, side='right')
