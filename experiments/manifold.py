"""Training-only PCA and held-out directional readout. Run from repository root."""
from pathlib import Path
import csv
import h5py
import matplotlib.pyplot as plt
import numpy as np

OUT = Path('outputs')
OUT.mkdir(exist_ok=True)
TIME = np.arange(-100, 241, 20)
RANKS = [1, 2, 3, 5, 10, 20, 40, 65]


def recording():
    with h5py.File('work/full.nwb') as f:
        t, u = f['intervals/trials'], f['units']
        keep = np.isin(t['split'][:], [b'train', b'val'])
        train = t['split'][:][keep] == b'train'
        bump = np.isfinite(t['bump_time'][:][keep])
        degrees = np.where(bump, t['bump_dir'][:][keep], t['target_dir'][:][keep])
        onset = np.rint(t['move_onset_time'][:][keep]*1000)
        edges = onset[:, None] + TIME
        lo, hi = edges[:, 0]-100, edges[:, -1]
        assert (lo >= t['start_time'][:][keep]*1000).all()
        assert (hi <= t['stop_time'][:][keep]*1000).all()
        obs = u['obs_intervals'][:].reshape(len(u['id']), -1, 2)*1000
        for a, b in zip(lo, hi):
            assert ((obs[:,:,0] <= a) & (obs[:,:,1] > b)).any(1).all()
        spikes = np.split(u['spike_times'][:]*1000, u['spike_times_index'][:-1])
        counts = np.stack([np.searchsorted(s, edges-1e-7) -
                           np.searchsorted(s, edges-100-1e-7) for s in spikes], -1)
    return counts, train, bump, degrees


def basis(x):
    flat = x.reshape(-1, x.shape[-1])
    return np.linalg.eigh(flat.T @ flat)[1][:, ::-1]


def direction(z, angles, fit, test):
    # One sample per trial. Predict the Cartesian components of a unit vector.
    x = z[:, TIME == 160, :].squeeze(1)
    y = np.column_stack((np.cos(np.radians(angles)), np.sin(np.radians(angles))))
    centered = x - x[fit].mean(0)
    a = centered[fit]
    w = np.linalg.solve(a.T@a + fit.sum()*.1*np.eye(a.shape[1]), a.T@(y[fit]-y[fit].mean(0)))
    pred = centered[test]@w + y[fit].mean(0)
    return np.sum((pred-y[test])**2, axis=1)


def main():
    counts, train, bump, angles = recording()
    rng = np.random.default_rng(42)
    ref = counts[train]
    x = (counts-ref.mean((0,1))) / ref.std((0,1))
    z = x @ basis(x[train])
    assert np.allclose((z*z).sum(-1), (x*x).sum(-1))
    energy = (z[~train]**2).sum((0,1))
    curve = energy.cumsum()/energy.sum()
    # A time-preserving control breaks cross-unit trial correspondence.
    null = []
    for _ in range(100):
        shuffled = x[train].copy()
        for j in range(x.shape[-1]):
            rng.shuffle(shuffled[:,:,j], axis=0)
        projected = x[~train] @ basis(shuffled)
        null.append((projected**2).sum((0,1)).cumsum()/energy.sum())
    control = np.mean(null, axis=0)
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout='constrained')
    ax = axes[0]
    ax.plot(np.arange(1,66), curve*100, color='#007b79', label='PCA')
    ax.plot(np.arange(1,66), control*100, '--', color='#88949c', label='Trial-shuffled fit')
    ax.set(xlabel='Components retained', ylabel='Held-out energy (%)', title='Population reconstruction')
    ax.legend(frameon=False)
    for flag, label, color in [(False,'Reach','#007b79'), (True,'Bump','#c8582b')]:
        fit, test = train & (bump==flag), ~train & (bump==flag)
        base = direction(z[:,:,:0], angles, fit, test)
        scores = []
        full = direction(z, angles, fit, test)
        boot = rng.integers(test.sum(), size=(2000,test.sum()))
        for k in RANKS:
            loss = direction(z[:,:,:k], angles, fit, test)
            score = 1-loss.mean()/base.mean()
            scores.append(score)
            low, high = np.percentile(1-loss[boot].mean(1)/base[boot].mean(1), [2.5,97.5])
            gap = (loss-full)
            bounds = np.percentile(gap[boot].mean(1)/base[boot].mean(1), [2.5,97.5])
            rows.append([label,k,curve[k-1],control[k-1],score,low,high, gap.mean()/base.mean(),*bounds])
        axes[1].plot(RANKS, scores, 'o-', color=color, label=label)
        for angle in [0,180]:
            m = test & (angles==angle)
            path = z[m,:,:2].mean(0)
            axes[2].plot(*path.T, color=color, ls='-' if angle==0 else '--',
                         label=f'{label} {angle}° (n={m.sum()})')
            axes[2].scatter(*path[-1], color=color, s=35)
    axes[1].set(title='Direction at +160 ms', xlabel='Components retained',
                ylabel='Squared error reduction vs mean', xscale='log', xticks=RANKS)
    axes[1].set_xticks(RANKS, labels=RANKS)
    axes[2].set(title='Validation means · dot marks end', xlabel='PC 1', ylabel='PC 2')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.13)
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(OUT/'manifold.png', dpi=150)
    with (OUT/'manifold.csv').open('w') as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(['condition','PCs','energy','shuffled_energy','direction_gain','low95','high95','gap_to_full','gap_low95','gap_high95'])
        writer.writerows(rows)


if __name__ == '__main__':
    main()
