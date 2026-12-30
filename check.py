"""Solve the flow problem of Theorem 1.1 on random states and measurements, evaluate the example of Theorem 1.2;
test Theorem 1.4 and the qubit remark on examples.

No proof uses this program.
"""
import math

import numpy as np

rng = np.random.default_rng(20261230)


def random_measurement(dim, outcomes):
    blocks = [rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim)) for _ in range(outcomes)]
    positive = [b @ b.conj().T for b in blocks]
    values, vectors = np.linalg.eigh(sum(positive))
    half = (vectors / np.sqrt(values)) @ vectors.conj().T
    return [half @ p @ half for p in positive]


def random_basis(dim):
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim)))
    return [np.outer(q[:, k], q[:, k].conj()) for k in range(dim)]


def random_state(dim, rank):
    v = rng.standard_normal((dim, rank)) + 1j * rng.standard_normal((dim, rank))
    rho = v @ v.conj().T
    return rho / np.trace(rho).real


def max_flow(p, r, caps):
    """Shortest augmenting paths in the network source -> i -> j -> sink."""
    m, n = caps.shape
    size = m + n + 2
    s, t = size - 2, size - 1
    residual = np.zeros((size, size))
    residual[s, :m] = p
    residual[:m, m:m + n] = caps
    residual[m:m + n, t] = r
    total = 0.0
    while True:
        parent = {s: None}
        queue = [s]
        for u in queue:
            for v in np.nonzero(residual[u] > 1e-13)[0]:
                if int(v) not in parent:
                    parent[int(v)] = u
                    queue.append(int(v))
        if t not in parent:
            return total
        path, v = [], t
        while parent[v] is not None:
            path.append((parent[v], v))
            v = parent[v]
        amount = min(residual[u, v] for u, v in path)
        for u, v in path:
            residual[u, v] -= amount
            residual[v, u] += amount
        total += amount


smallest = 1.0
for trial in range(600):
    dim = int(rng.integers(2, 7))
    rho = random_state(dim, int(rng.integers(1, dim + 1)))
    if trial % 2:
        first, second = random_basis(dim), random_basis(dim)
    else:
        first = random_measurement(dim, int(rng.integers(2, 6)))
        second = random_measurement(dim, int(rng.integers(2, 6)))
    p = np.array([np.trace(rho @ f).real for f in first])
    r = np.array([np.trace(rho @ e).real for e in second])
    q = np.array([[np.trace(rho @ f @ e).real for e in second] for f in first])
    smallest = min(smallest, max_flow(p, r, 2 * np.clip(q, 0, None)))
print(f"random states and measurements: smallest maximal flow {smallest:.12f} (theorem: 1)")
assert smallest > 1 - 1e-8

for eps in (0.5, 0.1, 0.01):
    for theta in (0.1, 0.01, 0.0001):
        beta1 = math.cos(theta) * math.sqrt(1 - eps) + math.sin(theta) * math.sqrt(eps)
        beta2 = math.sin(theta) * math.sqrt(1 - eps) - math.cos(theta) * math.sqrt(eps)
        forced = eps - beta2 ** 2
        ratio = forced / abs(beta1 * math.sqrt(eps) * math.sin(theta))
        column = forced ** 2 / math.sin(theta) ** 2 / eps
        print(f"eps {eps:<5} theta {theta:<7} forced/|q| {ratio:.5f}  column ratio {column:.5f}")

# Theorem 1.4: among the couplings, one with the smallest trace follows the current to first order.
from scipy.optimize import linprog

worst = []
for tau in (1e-2, 1e-3, 1e-4):
    rng = np.random.default_rng(7)
    errors = []
    for trial in range(40):
        dim = int(rng.integers(2, 6))
        psi = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
        if trial % 2:
            psi[0] *= 1e-3
        psi /= np.linalg.norm(psi)
        h = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
        h = (h + h.conj().T) / 2
        values, vectors = np.linalg.eigh(h)
        step = (vectors * np.exp(-1j * tau * values)) @ vectors.conj().T
        later = step @ psi
        r, p = np.abs(psi) ** 2, np.abs(later) ** 2
        # q_ij = Re <psi, step* P_i step P_j psi>
        q = np.real(later.conj()[:, None] * step * psi[None, :])
        current = 2 * np.imag(psi.conj()[:, None] * h * psi[None, :])
        pairs = [(i, j) for i in range(dim) for j in range(dim) if i != j]
        divergence = np.zeros((dim, len(pairs)))
        for k, (i, j) in enumerate(pairs):
            divergence[i, k] += 1
            divergence[j, k] -= 1
        bounds = [(0, 2 * max(q[i, j], 0) / tau) for i, j in pairs]
        # the diagonal entries r_j - tau * (column sum of x) lie between 0 and 2 q_jj^+
        columns = np.array([[1.0 if j == c else 0.0 for i, j in pairs] for c in range(dim)])
        limits = np.concatenate([r / tau, (2 * np.clip(np.diag(q), 0, None) - r) / tau])
        best = linprog(-np.ones(len(pairs)), A_ub=np.vstack([columns, -columns]), b_ub=limits,
                       A_eq=divergence[:-1], b_eq=((p - r) / tau)[:-1], bounds=bounds, method="highs")
        assert best.status == 0, best.message
        errors.append(max(abs(best.x[k] - max(current[i, j], 0)) for k, (i, j) in enumerate(pairs)))
    worst.append(max(errors))
    print(f"tau {tau:g}: largest |Gamma/tau - J+| over 40 random (H, psi): {max(errors):.3e}")
assert worst[2] < worst[1] < worst[0]

# Remark on the Pauli bases X and Z of a qubit: the best constant is 4 - 2 sqrt 2.
def constant(x, z):
    signs = (1, -1)
    p = np.array([(1 + s * x) / 2 for s in signs])
    r = np.array([(1 + t * z) / 2 for t in signs])
    q = np.clip(np.array([[(1 + s * x + t * z) / 4 for t in signs] for s in signs]), 0, None)
    low, high = 0.5, 2.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (low, middle) if max_flow(p, r, middle * q) > 1 - 1e-12 else (middle, high)
    return high

grid = [(a * math.cos(w), a * math.sin(w)) for a in np.linspace(0, 1, 11) for w in np.linspace(0, 2 * math.pi, 41)]
largest = max(constant(x, z) for x, z in grid)
print(f"Pauli bases: largest constant on the grid {largest:.6f}, 4 - 2 sqrt 2 = {4 - 2 * math.sqrt(2):.6f}")
assert abs(largest - (4 - 2 * math.sqrt(2))) < 1e-5

# Corollary 1.5: the sum over the steps of |Gamma - Gamma'|, which bounds the total variation distance, is of order tau.
# Gamma' is the joint law of Bell's process at the two ends of a step, from its Kolmogorov equation (Runge-Kutta).
rng = np.random.default_rng(11)
dim = 3
h = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
h = (h + h.conj().T) / 2
psi0 = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
psi0 /= np.linalg.norm(psi0)
values, vectors = np.linalg.eigh(h)


def state(t):
    return vectors @ (np.exp(-1j * t * values) * (vectors.conj().T @ psi0))


def generator(t):
    psi = state(t)
    current = 2 * np.imag(psi.conj()[:, None] * h * psi[None, :])
    rates = np.clip(current, 0, None) / np.abs(psi)[None, :] ** 2
    np.fill_diagonal(rates, 0)
    return rates - np.diag(rates.sum(axis=0))


pairs = [(i, j) for i in range(dim) for j in range(dim) if i != j]
divergence = np.zeros((dim, len(pairs)))
for k, (i, j) in enumerate(pairs):
    divergence[i, k] += 1
    divergence[j, k] -= 1
columns = np.array([[1.0 if j == c else 0.0 for i, j in pairs] for c in range(dim)])
totals = []
for steps in (20, 40, 80):
    tau, total = 1.0 / steps, 0.0
    for k in range(steps):
        psi = state(k * tau)
        later = state((k + 1) * tau)
        r, p = np.abs(psi) ** 2, np.abs(later) ** 2
        step = (vectors * np.exp(-1j * tau * values)) @ vectors.conj().T
        q = np.real(later.conj()[:, None] * step * psi[None, :])
        bounds = [(0, 2 * max(q[i, j], 0) / tau) for i, j in pairs]
        limits = np.concatenate([r / tau, (2 * np.clip(np.diag(q), 0, None) - r) / tau])
        best = linprog(-np.ones(len(pairs)), A_ub=np.vstack([columns, -columns]), b_ub=limits,
                       A_eq=divergence[:-1], b_eq=((p - r) / tau)[:-1], bounds=bounds, method="highs")
        assert best.status == 0, best.message
        transition, h_sub, t = np.eye(dim), tau / 200, k * tau
        for _ in range(200):
            a = generator(t) @ transition
            b = generator(t + h_sub / 2) @ (transition + h_sub / 2 * a)
            c = generator(t + h_sub / 2) @ (transition + h_sub / 2 * b)
            d = generator(t + h_sub) @ (transition + h_sub * c)
            transition, t = transition + h_sub / 6 * (a + 2 * b + 2 * c + d), t + h_sub
        assert np.abs(transition @ r - p).max() < 1e-5
        total += sum(abs(tau * best.x[n] - transition[i, j] * r[j]) for n, (i, j) in enumerate(pairs))
    totals.append(total)
    print(f"tau 1/{steps}: sum over steps of |Gamma - Gamma'| = {total:.4e}, divided by tau {total * steps:.4f}")
assert totals[2] < 0.6 * totals[1] and totals[1] < 0.6 * totals[0]

# Proposition 1.6: on the path 1-2-3 the quasiprobability of the step 1 -> 3 is negative, so no coupling of Theorem 1.1
# makes it, while Bell's process does with probability about (2/3) sin^2(pi/8) tau^2.
h = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=complex)
psi0 = np.array([np.exp(1j * math.pi / 8), 1, np.exp(-1j * math.pi / 8)]) / math.sqrt(3)
values, vectors = np.linalg.eigh(h)
limit = (2 / 3) * math.sin(math.pi / 8) ** 2
for tau in (0.1, 0.03, 0.01, 0.003):
    step = (vectors * np.exp(-1j * tau * values)) @ vectors.conj().T
    largest = max(np.real((step @ state(t))[2].conj() * step[2, 0] * state(t)[0]) for t in np.linspace(0, 0.2, 21))
    column, h_sub, t = np.array([abs(psi0[0]) ** 2, 0.0, 0.0]), tau / 200, 0.0
    for _ in range(200):
        a = generator(t) @ column
        b = generator(t + h_sub / 2) @ (column + h_sub / 2 * a)
        c = generator(t + h_sub / 2) @ (column + h_sub / 2 * b)
        d = generator(t + h_sub) @ (column + h_sub * c)
        column, t = column + h_sub / 6 * (a + 2 * b + 2 * c + d), t + h_sub
    print(f"tau {tau:g}: largest q_31 for t in [0, 0.2] {largest:.2e}; P(Y_tau=3, Y_0=1)/tau^2 = "
          f"{column[2] / tau ** 2:.4f} (limit {limit:.4f})")
    assert largest < 0
assert abs(column[2] / tau ** 2 - limit) < 0.01 * limit
print("PASSED")
