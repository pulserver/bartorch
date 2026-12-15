# Operator algebra

```{admonition} TL;DR
:class: tldr

- `@` composes, `+` adds, `.H` is the adjoint, and the dot-product test checks any adjoint.
- Products of diagonals around one encoding are lowered into the encoding form; other combinations run as a chain.
```

Encodings and penalty transforms are linear operators, and a reconstruction often needs combinations of them: a field-map correction multiplied into the encoding, two encodings stacked, a gradient in front of a penalty. bartorch operators combine with Python operators, and a combination stays one BART operator.

## Composition, sums and adjoints

`A @ B` applies `B` first; `A + B` and `A - B` need equal shapes; `c * A`
scales by a number, and `*` between two operators is refused. `A.H` is the
adjoint, `A.T` the adjoint without conjugation, `A.gram()` is $A^H A$ and
`A.cogram()` is $A A^H$. `A[0]` restricts the output as tensor indexing does.
{func}`~bartorch.linop.concatenate` (vertical stacking) applies every operator
to one input, {func}`~bartorch.linop.hstack` splits the input and adds the
outputs, and {func}`~bartorch.linop.block_diag` gives each operator its own
part of both. A user-defined operator defines `forward` and `adjoint`, and each
application crosses into Python once. Check any adjoint with the dot-product
test, $\langle A x, y \rangle = \langle x, A^H y \rangle$ for random $x$, $y$:

```python
lhs = torch.vdot(A(x).flatten(), y.flatten())
rhs = torch.vdot(x.flatten(), A.H(y).flatten())
```

A product of diagonals around one encoding, or a sum of such products sharing
the encoding, is lowered into the form when the operator is first applied,
solved, or asked for `.plan`. Anything else is built as BART's chain of
operators, with the same result at a higher cost; `plan.contraction` is then
`"chained"` or `plan.executor` is `"chain"`. The planner's rules and every
field of the plan are in {doc}`../developer-guide/internals/encoding`.

An objective is now a set of operators and penalties. Which algorithm minimizes it depends on how they are arranged.

:::{note}
- {doc}`../api/linop`: {func}`~bartorch.linop.concatenate`, {func}`~bartorch.linop.hstack`, {func}`~bartorch.linop.block_diag` and the operator classes.
:::

:::{tip}
- {doc}`../auto_examples/03-regularization/01-operators-and-solvers`: an operator written in Python, composed with the SENSE operator, and its adjoint checked.
:::
