# A joint distribution inside the Margenau-Hill quasiprobability

[Paper (PDF)](main.pdf) · [LaTeX source](main.tex)

For a state rho and two measurements {F_i} and {E_j} on a finite-dimensional space, the numbers Re tr(rho F_i E_j)
have the two outcome distributions as marginals but can be negative. The paper shows:

- there is always a joint distribution with those marginals which is at most twice the positive part of
  Re tr(rho F_i E_j) at every (i,j);
- the factor 2 cannot be lowered, already for a pure state of a qubit and two orthonormal bases;
- for a quantum evolution cut into steps of length tau, the couplings of this kind which change the outcome with the
  largest probability follow the probability current with an error of order tau^2, uniformly in the state, and the
  Markov chains built from them converge to Bell's jump process in total variation at the rate tau, which cannot
  be improved.

The last point bears on Barrett, Leifer and Tumulka, "Bell's jump process in discrete time" (2005). They showed that
the current formed from the same numbers can move more probability than a label carries. Here only an upper bound is
put on each transition. The results are not checked by a mathematician, a
physicist or a proof assistant.

## Checks

`python check.py` (Python 3 with NumPy and SciPy) solves the flow problem on random states and measurements, evaluates
the example which shows that 2 is optimal, and tests the short-step theorem and the constant for the Pauli bases of a
qubit. Its output is in `check_out.txt`. No proof relies on it.
