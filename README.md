# A joint distribution inside the Margenau-Hill quasiprobability

[Paper (PDF)](main.pdf) · [LaTeX source](main.tex)

For a state rho and two measurements {F_i} and {E_j} on a finite-dimensional space, the numbers Re tr(rho F_i E_j)
have the two outcome distributions as marginals but can be negative. The paper shows:

- there is always a joint distribution with those marginals which is at most twice the positive part of
  Re tr(rho F_i E_j) at every (i,j);
- the factor 2 cannot be lowered, already for a pure state of a qubit and two orthonormal bases.

For a short time step this is the bound of Bell's jump process. The results are not checked by a mathematician, a
physicist or a proof assistant.

## Checks

`python check.py` (Python 3 with NumPy) solves the flow problem on random states and measurements and evaluates the
example which shows that 2 is optimal. Its output is in `check_out.txt`. No proof relies on it.
