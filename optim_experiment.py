import os
import pickle
import sys
import time
import json
import warnings
import numpy as np
from scipy.optimize import line_search
warnings.filterwarnings('ignore')
TARGET = 1e-06
N_RUNS = 30
DIMS = [2, 10, 30]

def sphere(x):
    return np.sum(x ** 2, axis=-1)

def sphere_g(x):
    return 2.0 * x

def rosenbrock(x):
    return np.sum(100.0 * (x[..., 1:] - x[..., :-1] ** 2) ** 2 + (1.0 - x[..., :-1]) ** 2, axis=-1)

def rosenbrock_g(x):
    g = np.zeros_like(x)
    xm, xp = (x[:-1], x[1:])
    g[:-1] = -400.0 * xm * (xp - xm ** 2) - 2.0 * (1.0 - xm)
    g[1:] += 200.0 * (xp - xm ** 2)
    return g

def rastrigin(x):
    n = x.shape[-1]
    return 10.0 * n + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x), axis=-1)

def rastrigin_g(x):
    return 2.0 * x + 20.0 * np.pi * np.sin(2.0 * np.pi * x)

def ackley(x):
    n = x.shape[-1]
    a, b, c = (20.0, 0.2, 2.0 * np.pi)
    s1 = np.sqrt(np.sum(x ** 2, axis=-1) / n)
    s2 = np.sum(np.cos(c * x), axis=-1) / n
    return -a * np.exp(-b * s1) - np.exp(s2) + a + np.e

def ackley_g(x):
    n = x.shape[-1]
    a, b, c = (20.0, 0.2, 2.0 * np.pi)
    r = np.sqrt(np.sum(x ** 2) / n)
    s2 = np.sum(np.cos(c * x)) / n
    if r < 1e-300:
        t1 = np.zeros_like(x)
    else:
        t1 = a * b * np.exp(-b * r) * x / (n * r)
    t2 = np.exp(s2) * c * np.sin(c * x) / n
    return t1 + t2
FUNCS = {'Sphere': dict(f=sphere, g=sphere_g, lo=-5.12, hi=5.12), 'Rosenbrock': dict(f=rosenbrock, g=rosenbrock_g, lo=-2.048, hi=2.048), 'Rastrigin': dict(f=rastrigin, g=rastrigin_g, lo=-5.12, hi=5.12), 'Ackley': dict(f=ackley, g=ackley_g, lo=-32.768, hi=32.768)}

class Done(Exception):
    pass

class Counter:

    def __init__(self, func, grad, budget, checkpoints, target=TARGET):
        self.func, self.grad = (func, grad)
        self.budget = budget
        self.cp = checkpoints
        self.cp_i = 0
        self.trace = np.full(len(checkpoints), np.nan)
        self.fe = 0
        self.nf = 0
        self.ng = 0
        self.best = np.inf
        self.target = target
        self.hit = None
        self._fx = None
        self._fv = None
        self._gx = None
        self._gv = None

    def _fill(self):
        while self.cp_i < len(self.cp) and self.cp[self.cp_i] <= self.fe:
            self.trace[self.cp_i] = self.best
            self.cp_i += 1

    def _record(self, fmin, fe_hit_offset=None):
        if fmin < self.best:
            self.best = fmin
        if self.hit is None and self.best <= self.target:
            self.hit = self.fe if fe_hit_offset is None else fe_hit_offset

    def f(self, x):
        if self._fx is not None and np.array_equal(x, self._fx):
            return self._fv
        if self.fe >= self.budget:
            raise Done
        v = float(self.func(x))
        self.fe += 1
        self.nf += 1
        self._record(v)
        self._fill()
        self._fx, self._fv = (x.copy(), v)
        if self.hit is not None:
            raise Done
        return v

    def g(self, x):
        if self._gx is not None and np.array_equal(x, self._gx):
            return self._gv
        if self.fe >= self.budget:
            raise Done
        v = self.grad(x)
        self.fe += 1
        self.ng += 1
        self._fill()
        self._gx, self._gv = (x.copy(), v)
        return v

    def fvec(self, X):
        m = X.shape[0]
        v = self.func(X)
        start = self.fe
        self.fe += m
        self.nf += m
        if self.hit is None:
            idx = np.nonzero(v <= self.target)[0]
            if idx.size:
                self.hit = start + int(idx[0]) + 1
        self.best = min(self.best, float(v.min()))
        self._fill()
        if self.hit is not None:
            raise Done
        return v

def gradient_run(C, x0, kind):
    x = x0.copy()
    f = C.f(x)
    g = C.g(x)
    d = -g
    f_prev = f + np.linalg.norm(g) / 2.0
    stagn = 0
    fails = 0
    c1 = 0.0001
    c2 = 0.9 if kind == 'sd' else 0.1
    while True:
        gn = np.linalg.norm(g)
        if gn < 1e-09:
            return True
        res = line_search(C.f, C.g, x, d, gfk=g, old_fval=f, old_old_fval=f_prev, c1=c1, c2=c2, maxiter=25)
        alpha = res[0]
        if alpha is None:
            if gn < 1e-06:
                return True
            slope = float(np.dot(g, d))
            a = 1.0 / max(1.0, np.linalg.norm(d))
            ok = False
            for _ in range(40):
                if C.f(x + a * d) <= f + c1 * a * slope:
                    ok = True
                    break
                a *= 0.5
            if not ok:
                fails += 1
                if fails >= 2 or np.array_equal(d, -g):
                    return True
                d = -g
                continue
            alpha = a
        fails = 0
        x_new = x + alpha * d
        f_new = C.f(x_new)
        g_new = C.g(x_new)
        if abs(f - f_new) <= 1e-15 * max(1.0, abs(f)):
            stagn += 1
            if stagn >= 10:
                return True
        else:
            stagn = 0
        if kind == 'sd':
            d = -g_new
        else:
            beta = max(0.0, float(np.dot(g_new, g_new - g)) / float(np.dot(g, g)))
            d = -g_new + beta * d
            if np.dot(d, g_new) >= 0:
                d = -g_new
        f_prev = f
        x, f, g = (x_new, f_new, g_new)

def run_gradient(name, n, kind, x0, rng, budget, cps, multistart=False):
    spec = FUNCS[name]
    C = Counter(spec['f'], spec['g'], budget, cps)
    try:
        first = True
        while True:
            start = x0 if first else rng.uniform(spec['lo'], spec['hi'], n)
            first = False
            gradient_run(C, start, kind)
            if not multistart:
                break
    except Done:
        pass
    return C

def run_ga(name, n, rng, budget, cps, pop=100, pc=0.9, eta_c=15.0, eta_m=20.0, tour=3, n_elite=2):
    spec = FUNCS[name]
    lo, hi = (spec['lo'], spec['hi'])
    C = Counter(spec['f'], spec['g'], budget, cps)
    pm = 1.0 / n
    try:
        X = rng.uniform(lo, hi, (pop, n))
        F = C.fvec(X)
        n_off = pop - n_elite
        n_off += n_off % 2
        while C.fe + n_off <= budget:
            cand = rng.integers(0, pop, (n_off, tour))
            win = cand[np.arange(n_off), np.argmin(F[cand], axis=1)]
            P = X[win]
            p1, p2 = (P[0::2], P[1::2])
            m = p1.shape[0]
            u = rng.random((m, n))
            beta = np.where(u <= 0.5, (2.0 * u) ** (1.0 / (eta_c + 1.0)), (1.0 / (2.0 * (1.0 - u) + 1e-300)) ** (1.0 / (eta_c + 1.0)))
            c1 = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
            c2 = 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2)
            do = rng.random((m, 1)) < pc
            swap = rng.random((m, n)) < 0.5
            c1 = np.where(do & swap, c1, p1)
            c2 = np.where(do & swap, c2, p2)
            O = np.vstack([c1, c2])
            mut = rng.random(O.shape) < pm
            u = rng.random(O.shape)
            delta = np.where(u < 0.5, (2.0 * u) ** (1.0 / (eta_m + 1.0)) - 1.0, 1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta_m + 1.0)))
            O = np.where(mut, O + delta * (hi - lo), O)
            O = np.clip(O, lo, hi)
            FO = C.fvec(O)
            el = np.argsort(F)[:n_elite]
            X = np.vstack([X[el], O])[:pop]
            F = np.concatenate([F[el], FO])[:pop]
    except Done:
        pass
    return C

def run_pso(name, n, rng, budget, cps, pop=50, w=0.729, c1=1.49445, c2=1.49445):
    spec = FUNCS[name]
    lo, hi = (spec['lo'], spec['hi'])
    C = Counter(spec['f'], spec['g'], budget, cps)
    vmax = 0.2 * (hi - lo)
    try:
        X = rng.uniform(lo, hi, (pop, n))
        V = rng.uniform(-vmax, vmax, (pop, n)) * 0.1
        F = C.fvec(X)
        PB, PF = (X.copy(), F.copy())
        gi = int(np.argmin(PF))
        GB, GF = (PB[gi].copy(), PF[gi])
        while C.fe + pop <= budget:
            r1, r2 = (rng.random((pop, n)), rng.random((pop, n)))
            V = w * V + c1 * r1 * (PB - X) + c2 * r2 * (GB - X)
            V = np.clip(V, -vmax, vmax)
            X = X + V
            out = (X < lo) | (X > hi)
            X = np.clip(X, lo, hi)
            V = np.where(out, 0.0, V)
            F = C.fvec(X)
            imp = F < PF
            PB[imp], PF[imp] = (X[imp], F[imp])
            gi = int(np.argmin(PF))
            if PF[gi] < GF:
                GB, GF = (PB[gi].copy(), PF[gi])
    except Done:
        pass
    return C
METHODS = ['SD', 'CG', 'CG-MS', 'GA', 'PSO']

def run_all(n_runs=N_RUNS, dims=DIMS, out='results.npz', log=sys.stdout):
    os.makedirs('cache', exist_ok=True)
    results = {}
    t_all = time.time()
    for name in FUNCS:
        for n in dims:
            budget = 5000 * n
            cps = np.unique(np.round(np.geomspace(1, budget, 90)).astype(int))
            for method in METHODS:
                cfile = f'cache/{name}_{n}_{method}.pkl'
                if os.path.exists(cfile):
                    results[name, n, method] = pickle.load(open(cfile, 'rb'))
                    continue
                t0 = time.time()
                finals, hits, fes, traces = ([], [], [], [])
                for k in range(n_runs):
                    ss = np.random.SeedSequence([list(FUNCS).index(name), n, k])
                    rng = np.random.default_rng(ss)
                    x0_rng = np.random.default_rng(np.random.SeedSequence([7, n, k]))
                    x0 = x0_rng.uniform(FUNCS[name]['lo'], FUNCS[name]['hi'], n)
                    if method in ('SD', 'CG'):
                        C = run_gradient(name, n, method.lower(), x0, rng, budget, cps)
                    elif method == 'CG-MS':
                        C = run_gradient(name, n, 'cg', x0, rng, budget, cps, multistart=True)
                    elif method == 'GA':
                        C = run_ga(name, n, rng, budget, cps)
                    else:
                        C = run_pso(name, n, rng, budget, cps)
                    tr = C.trace.copy()
                    last = np.nan
                    for i in range(len(tr)):
                        if np.isnan(tr[i]):
                            tr[i] = C.best
                    finals.append(C.best)
                    hits.append(C.hit if C.hit is not None else -1)
                    fes.append(C.fe)
                    traces.append(tr)
                results[name, n, method] = dict(final=np.array(finals), hit=np.array(hits), fe=np.array(fes), trace=np.array(traces), cps=cps, budget=budget)
                pickle.dump(results[name, n, method], open(cfile, 'wb'))
                sr = np.mean(np.array(hits) >= 0)
                print(f'{name:10s} n={n:2d} {method:6s} SR={sr:4.2f} median_f={np.median(finals):.3e} ({time.time() - t0:5.1f}s)', file=log, flush=True)
    print(f'total {time.time() - t_all:.0f}s', file=log, flush=True)
    return results
if __name__ == '__main__':
    nr = int(sys.argv[1]) if len(sys.argv) > 1 else N_RUNS
    res = run_all(n_runs=nr)
    with open('results.pkl', 'wb') as fh:
        pickle.dump(res, fh)
