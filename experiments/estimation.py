"""Cross-fit position observations and isotropic 40 ms noise scales."""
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
        truth = np.stack([pos[o+START[2:]+39] for o in on])*pos.attrs['conversion']*1000

    fold = blocks(len(ids))
    trials = []
    for k in [0, 1, 2, 3, None]:
        fit = np.ones(len(ids), bool) if k is None else fold != k
        errors = []
        for j in np.unique(fold[fit]):
            valid = fit & (fold == j)
            w, b = readout(y, truth, fit & ~valid)
            errors.append(history(y[valid])@w+b-truth[valid])
        params = dict(q=float(np.mean(np.diff(truth[fit], axis=1)**2)),
                      r=float(np.mean(np.concatenate(errors)**2)))
        if k is None:
            Path('simulation/scales.js').write_text('const SCALES='+json.dumps(params)+'\n'
                "if(typeof module!=='undefined')module.exports=SCALES\n")
            break
        w, b = readout(y, truth, fit)
        obs = history(y[~fit])@w+b
        for i, z in zip(np.where(~fit)[0], obs):
            trials.append(dict(block=k, bump=bool(bump[i]), params=params,
                               z=z.tolist(), truth=truth[i].tolist()))
    Path('work/observations.json').write_text(json.dumps(trials, allow_nan=False))


if __name__ == '__main__':
    main()
