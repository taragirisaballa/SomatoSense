"""Render a standalone local replay using the same fitted model as Stage 01."""
import json
from pathlib import Path
import numpy as np
import stage01 as s

trials = []
for i in np.flatnonzero(s.va):
    origin = s.on[i]
    spikes = [np.rint(a[(a >= origin-300-1e-7) & (a < origin+240-1e-7)]-origin).astype(int).tolist()
              for a in s.units]
    trials.append(dict(id=int(s.ix[i]), bump=round(s.bump[i]) if s.hit[i] else None,
                       spikes=spikes, real=s.Y[i].round(5).tolist(),
                       pred=s.P[i].round(5).tolist()))
from population import explore
groups = explore(s)
Path("outputs/tuning.txt").write_text("\n".join(g["report"] for g in groups)+"\n")
data = dict(groups=groups, model=[v.tolist() for v in s.decoder], ids=s.u['id'][:].tolist(), trials=trials, widths=s.band.tolist(), times=s.ms.tolist())
Path('replay.html').write_text(Path('viewer.html').read_text().replace(
    '/*DATA*/null', json.dumps(data, allow_nan=False)))
