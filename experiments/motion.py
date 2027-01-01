"""Nested position and backward velocity readouts from identical spike histories."""
import json
from pathlib import Path
import h5py
import numpy as np
from encoding import load, blocks, START
from noise_audit import readout, history


def main():
    ids, _, bump, _, y = load()
    with h5py.File('work/full.nwb') as f:
        t = f['intervals/trials']
        keep = np.isin(t['split'][:], [b'train', b'val'])
        np.testing.assert_array_equal(ids, t['id'][:][keep])
        on = np.rint(t['move_onset_time'][:][keep]*1000).astype(int)
        pos = f['processing/behavior/hand_pos/data']
        path = np.stack([pos[o+START[1:]+39] for o in on])*pos.attrs['conversion']*1000
    target = np.dstack([path[:, 1:], np.diff(path, axis=1)])
    fold = blocks(len(ids))
    features = history(y)

    def predict(train, test):
        assert not (train & test).any()
        w, b = readout(y, target, train)
        z = features[test]@w+b
        return [dict(bump=bool(label), obs=a.tolist(), truth=x.tolist())
                for label, a, x in zip(bump[test], z, target[test])]

    runs = []
    for k in range(4):
        fit = fold != k
        inner = []
        for j in np.unique(fold[fit]):
            inner.extend(predict(fit & (fold != j), fit & (fold == j)))
        runs.append(dict(inner=inner, test=predict(fit, ~fit)))
    w, b = readout(y, target, np.ones(len(ids), bool))
    model = dict(w=w[:, 2:].tolist(), b=b[2:].tolist())
    Path('work/motion.json').write_text(json.dumps(dict(runs=runs, model=model,
        check=[features[0, 0].tolist(), (features[0, 0]@w+b)[2:].tolist()]), allow_nan=False))


if __name__ == '__main__':
    main()
