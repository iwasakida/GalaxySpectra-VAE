"""Growth rules adapted from pygsom d81aff2 (MIT, see THIRD_PARTY_LICENSE.txt)."""

import numpy as np


class GrowthLattice:
    """Four-neighbor lattice with a fixed storage capacity and adaptive occupancy."""

    def __init__(self, mean, threshold, flux, valid, capacity=2048):
        self.threshold = threshold
        self.node_list = np.zeros((capacity, len(mean)), dtype=np.float32)
        self.node_coordinate = np.zeros((capacity, 2), dtype=np.int32)
        self.node_errors = np.zeros(capacity, dtype=np.longdouble)
        self.map = {}
        self.node_count = 0
        for (x, y), weights in zip(
            ((0, 0), (0, 1), (1, 0), (1, 1)), np.where(valid, flux, mean), strict=True
        ):
            self.insert(x, y, weights)

    def insert(self, x, y, weights):
        n = self.node_count
        if n >= len(self.node_list):
            raise RuntimeError("GSOM exceeded its allocated lattice capacity")
        self.node_list[n] = weights
        self.node_coordinate[n] = x, y
        self.map[x, y] = n
        self.node_count += 1

    def grow(self, wx, wy, x, y):
        winner = self.node_list[self.map[wx, wy]]
        dx, dy = x - wx, y - wy
        ahead, back = (x + dx, y + dy), (wx - dx, wy - dy)
        if ahead in self.map:
            weights = (winner + self.node_list[self.map[ahead]]) * 0.5
        elif back in self.map:
            weights = 2 * winner - self.node_list[self.map[back]]
        else:
            weights = winner
        self.insert(x, y, weights)

    def distribute_error(self, x, y, winner):
        neighbors = ((x - 1, y), (x + 1, y), (x, y + 1), (x, y - 1))
        if all(coord in self.map for coord in neighbors):
            for coord in neighbors:
                self.node_errors[self.map[coord]] *= 1.1
        else:
            for nx, ny in neighbors:
                if (nx, ny) not in self.map:
                    self.grow(x, y, nx, ny)
        self.node_errors[winner] = self.threshold / 2
