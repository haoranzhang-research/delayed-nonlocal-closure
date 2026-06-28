"""Stochastic agent simulator (synchronous tau-leaping with a delay ring buffer)
and its mean-field DDE integrator, both for the general scalar model.

Each site holds K binary agents; all K agents at a site see the same local
excitatory signal m_i and the same delayed nonlocal inhibitory signal I_i, so the
per-step flip counts are exact Binomial draws. K=1 is the original binary model;
K -> inf recovers the mean-field lattice DDE. The agent and mean-field integrators
share the lattice, kernels, and (quenched) delay realisation, so any discrepancy
measures *closure* error, not model mismatch.
"""

from __future__ import annotations

import numpy as np

from .model import Model, make_kernel, local_average, sample_delays


# ===========================================================================
#  Agent simulator
# ===========================================================================

class AgentSimulator:
    def __init__(self, m: Model, rng=None, delays=None):
        self.m = m
        self.rng = rng if rng is not None else np.random.default_rng(m.seed)
        self.kernel_fft = np.fft.rfft(make_kernel(m))
        self.delays = sample_delays(m, self.rng) if delays is None else delays
        self.lags = np.clip(np.rint(self.delays / m.dt).astype(int), 1, m.buffer_len - 1)
        self._cols = np.arange(m.N)
        self.reset()

    def reset(self, init="uniform", level=0.6, front_width=10):
        m = self.m; K = m.K
        if isinstance(init, np.ndarray):
            n0 = np.clip(np.rint(init * K), 0, K).astype(np.int32)
        elif init == "uniform":
            n0 = self.rng.binomial(K, level, size=m.N).astype(np.int32)
        elif init == "front":
            n0 = np.zeros(m.N, dtype=np.int32); n0[:front_width] = K
        elif init == "empty":
            n0 = np.zeros(m.N, dtype=np.int32)
        else:
            raise ValueError(init)
        self.n = n0
        self.phi = n0.astype(np.float64) / K
        self.hist = np.tile(self.phi, (m.buffer_len, 1))
        self.ptr = 0; self.t = 0.0

    def _delayed_phi(self):
        rows = (self.ptr - self.lags) % self.m.buffer_len
        return self.hist[rows, self._cols]

    def rates(self):
        m = self.m
        loc = local_average(self.phi, m.local_radius)
        phi_d = self._delayed_phi()
        I = np.fft.irfft(self.kernel_fft * np.fft.rfft(phi_d), n=m.N)
        return m.R01(loc), m.R10(I)

    def step(self):
        m = self.m; K = m.K
        r01, r10 = self.rates()
        p_on = 1.0 - np.exp(-np.clip(r01, 0, None) * m.dt)
        p_off = 1.0 - np.exp(-np.clip(r10, 0, None) * m.dt)
        turned_on = self.rng.binomial(K - self.n, p_on)
        turned_off = self.rng.binomial(self.n, p_off)
        self.n = (self.n + turned_on - turned_off).astype(np.int32)
        self.phi = self.n.astype(np.float64) / K
        self.ptr = (self.ptr + 1) % m.buffer_len
        self.hist[self.ptr] = self.phi
        self.t += m.dt

    def run(self, T, record_every=1):
        n_steps = int(round(T / self.m.dt))
        n_rec = n_steps // record_every + 1
        times = np.empty(n_rec); rec = np.empty((n_rec, self.m.N))
        times[0], rec[0] = self.t, self.phi
        k = 1
        for step in range(1, n_steps + 1):
            self.step()
            if step % record_every == 0:
                times[k], rec[k] = self.t, self.phi; k += 1
        return times[:k], rec[:k]


def ensemble_global_activity(m: Model, n_reps, T, init="uniform", level=0.6,
                             record_every=1, base_seed=None, shared_delays=None,
                             transient_frac=0.0):
    """Run n_reps agent sims (shared quenched delays if given). Returns
    (times, globals[rep,time]) where globals = phibar(t)."""
    base_seed = m.seed if base_seed is None else base_seed
    times = None; globs = []
    for rep in range(n_reps):
        rng = np.random.default_rng(base_seed + 1000 * rep)
        sim = AgentSimulator(m, rng=rng, delays=shared_delays)
        sim.reset(init=init, level=level)
        t, rec = sim.run(T, record_every=record_every)
        times = t; globs.append(rec.mean(axis=1))
    return times, np.array(globs)


# ===========================================================================
#  Mean-field DDE integrator (Heun)
# ===========================================================================

class MeanFieldSimulator:
    def __init__(self, m: Model, delays=None, rng=None):
        self.m = m
        rng = rng if rng is not None else np.random.default_rng(m.seed)
        self.kernel_fft = np.fft.rfft(make_kernel(m))
        self.delays = sample_delays(m, rng) if delays is None else delays
        self.lags = np.clip(np.rint(self.delays / m.dt).astype(int), 1, m.buffer_len - 1)
        self._cols = np.arange(m.N)
        self.reset()

    def reset(self, init="uniform", level=0.6, front_width=10):
        m = self.m
        if isinstance(init, np.ndarray):
            phi0 = init.astype(np.float64)
        elif init == "uniform":
            phi0 = np.full(m.N, level)
        elif init == "front":
            phi0 = np.zeros(m.N); phi0[:front_width] = 1.0
        elif init == "empty":
            phi0 = np.zeros(m.N)
        else:
            raise ValueError(init)
        self.phi = phi0
        self.hist = np.tile(phi0, (m.buffer_len, 1))
        self.ptr = 0; self.t = 0.0

    def _delayed(self, extra_lag=0):
        rows = (self.ptr - (self.lags - extra_lag).clip(0)) % self.m.buffer_len
        return self.hist[rows, self._cols]

    def _rhs(self, phi, phi_delayed):
        m = self.m
        loc = local_average(phi, m.local_radius)
        I = np.fft.irfft(self.kernel_fft * np.fft.rfft(phi_delayed), n=m.N)
        return (1.0 - phi) * m.R01(loc) - phi * m.R10(I)

    def step(self):
        m = self.m
        d_t = self._delayed()
        k1 = self._rhs(self.phi, d_t)
        phi_pred = np.clip(self.phi + m.dt * k1, 0.0, 1.0)
        d_tp = self._delayed(extra_lag=1)
        k2 = self._rhs(phi_pred, d_tp)
        self.phi = np.clip(self.phi + 0.5 * m.dt * (k1 + k2), 0.0, 1.0)
        self.ptr = (self.ptr + 1) % m.buffer_len
        self.hist[self.ptr] = self.phi
        self.t += m.dt

    def run(self, T, record_every=1):
        n_steps = int(round(T / self.m.dt))
        n_rec = n_steps // record_every + 1
        times = np.empty(n_rec); rec = np.empty((n_rec, self.m.N))
        times[0], rec[0] = self.t, self.phi
        k = 1
        for step in range(1, n_steps + 1):
            self.step()
            if step % record_every == 0:
                times[k], rec[k] = self.t, self.phi; k += 1
        return times[:k], rec[:k]
