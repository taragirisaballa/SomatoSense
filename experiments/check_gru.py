"""Finite differences for every parameter of a tiny recurrent model."""
from temporal import network, np

rng = np.random.default_rng(10)
x = rng.normal(size=(4,6,3))
y = np.array([1.,0.,0.,1.])
params = [rng.normal(size=s)*.3 for s in [(3,6),(2,6),6,(2,1),1]]


def loss():
    f = network(x,params)
    return np.mean(np.logaddexp(0,f)-y*f)


for p,grad in zip(params,network(x,params,y)):
    for i in np.ndindex(p.shape):
        old = p[i]
        p[i] = old+1e-5
        plus = loss()
        p[i] = old-1e-5
        minus = loss()
        p[i] = old
        np.testing.assert_allclose(grad[i],(plus-minus)/2e-5,atol=1e-8)
print('GRU gradients verified')
