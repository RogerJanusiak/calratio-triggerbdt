import numpy as np

colors = {
    "l1": "#0072B2",
    "gev": "#E69F00",
    "calratio": "#D55E00",
    "track": "#56B4E9",
}


class WeightedCounter:
    def __init__(self, n_thresholds=1):
        self.total_weight = 0.0
        self.total_weight_sq = 0.0
        self.fired_weight = np.zeros(n_thresholds)
        self.fired_count = np.zeros(n_thresholds, dtype=np.int64)
        self.fired_weight_sq = np.zeros(n_thresholds)

    def add(self, weight, fired):
        weight = np.asarray(weight, dtype=np.float64)
        self.total_weight += weight.sum()
        weight_sq = weight**2
        self.total_weight_sq += weight_sq.sum()
        for i, mask in enumerate(fired):
            self.fired_count[i] += np.count_nonzero(mask)
            self.fired_weight[i] += weight[mask].sum()
            self.fired_weight_sq[i] += weight_sq[mask].sum()

    def __iadd__(self, other: "WeightedCounter") -> "WeightedCounter":
        self.total_weight += other.total_weight
        self.total_weight_sq += other.total_weight_sq
        self.fired_weight += other.fired_weight
        self.fired_weight_sq += other.fired_weight_sq
        self.fired_count += other.fired_count
        return self

    def scale(self, factor):
        self.total_weight *= factor
        self.fired_weight *= factor
        self.fired_weight_sq *= factor**2
        self.total_weight_sq *= factor**2

    def efficiency(self):
        total = self.total_weight
        efficiency = self.fired_weight / total if total > 0 else np.zeros_like(self.fired_weight)

        n_eff = (total**2 / self.total_weight_sq) if self.total_weight_sq > 0 else 0.0
        error = (
            np.sqrt(efficiency * (1 - efficiency) / n_eff) if n_eff > 0 else np.zeros_like(efficiency)
        )
        return efficiency, error
