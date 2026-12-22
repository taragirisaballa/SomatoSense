"""Stage 02a. Predict unit rates from task direction, separately by condition."""
import numpy as np


def explore(s):
    rng = np.random.default_rng(42)
    groups = []
    for hit, name in [(False, 'Reach target'), (True, 'Bump direction')]:
        mask = s.hit == hit
        train = s.tr[mask]
        angle = s.t['bump_dir' if hit else 'target_dir'][:][s.ix[mask]]
        levels = np.arange(0, 360, 45)
        assert set(angle) == set(levels)
        onset = s.on[mask]
        rates = np.stack([(np.searchsorted(a, onset+150-1e-7) -
                           np.searchsorted(a, onset-1e-7)) / .15 for a in s.units], axis=1)

        def design(degrees):
            theta = np.deg2rad(degrees)
            return np.column_stack([np.ones(len(theta)), np.cos(theta), np.sin(theta)])

        x = design(angle)
        beta = np.linalg.lstsq(x[train], rates[train], rcond=None)[0]
        pred = x[~train] @ beta
        actual = rates[~train]
        base = rates[train].mean(axis=0)
        # Paired improvement over a unit's own training mean, in squared Hz.
        gain = (actual-base)**2 - (actual-pred)**2
        boot = rng.integers(len(actual), size=(5000, len(actual)))
        ci = np.percentile(gain.mean(axis=1)[boot].mean(axis=1), [2.5, 97.5])
        # Shuffle whole trials together to preserve correlations across units.
        null = np.array([((actual-pred[rng.permutation(len(pred))])**2).mean()
                         for _ in range(4999)])
        p = (1 + np.sum(null <= ((actual-pred)**2).mean())) / 5000
        report = (f'{name}: {train.sum()} train / {len(actual)} validation, '
                  f'{(gain.mean(0)>0).sum()}/65 units improved, '
                  f'population MSE reduction {100*gain.mean()/((actual-base)**2).mean():.2f}%, '
                  f'mean gain {gain.mean():.2f} Hz² (95% CI {ci[0]:.2f} to {ci[1]:.2f}), '
                  f'permutation p={p:.4f}')
        bins = []
        for degree in levels:
            subsets = [rates[(angle == degree) & m] for m in (train, ~train)]
            assert min(map(len, subsets)) > 0
            bins.append(dict(n=list(map(len, subsets)),
                             means=[a.mean(0).tolist() for a in subsets]))
        groups.append(dict(name=name, report=report, bins=bins, beta=beta.T.tolist(),
                           gain=gain.mean(0).tolist(), base=base.tolist()))
    return groups
