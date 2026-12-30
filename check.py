"""Solve the flow problem of Theorem 1.1 on random states and measurements, and evaluate the example of Theorem 1.2.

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
for trial in range(1500):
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
print("PASSED")
