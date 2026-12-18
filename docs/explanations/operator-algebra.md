# Operator algebra

```{admonition} TL;DR
:class: tldr

- `@` composes, `+` adds, `.H` is the adjoint, and the dot-product test checks any adjoint.
- Products of diagonals around one encoding are lowered into the encoding form; other combinations run as a chain.
```

A reconstruction may combine several linear operations: coil sensitivities, Fourier transforms, sampling, field correction and regularizer transforms. Their algebra specifies a composite operator without assembling a matrix. bartorch recognizes structured MRI encodings and can evaluate them together as a native operator.

## Composition, sums and adjoints

`A @ B` applies `B` first; `A + B` and `A - B` require equal shapes; `c * A`
scales by a number, and multiplication of two operators with `*` is unsupported. `A.H` is the
adjoint, `A.T` the adjoint without conjugation, `A.gram()` is $A^H A$ and
`A.cogram()` is $A A^H$. `A[0]` selects output elements using tensor indexing.
{func}`~bartorch.linop.concatenate` (vertical stacking) applies every operator
to one input, {func}`~bartorch.linop.hstack` splits the input and adds the
outputs, and {func}`~bartorch.linop.block_diag` applies each operator to its corresponding input and output block. Custom Python operators implement `forward` and `adjoint`; each application incurs one Python callback. For complex-linear operators, verify the adjoint numerically with the dot-product test, $\langle A x, y \rangle = \langle x, A^H y \rangle$ for random $x$, $y$:

```python
lhs = torch.vdot(A(x).flatten(), y.flatten())
rhs = torch.vdot(x.flatten(), A.H(y).flatten())
torch.testing.assert_close(lhs, rhs, rtol=1e-4, atol=1e-5)
```

For real-linear operators on complex arrays (for example, complex conjugation), compare the real parts of these inner products.

A product of diagonals around one encoding, or a sum of such products sharing
the encoding, is lowered into the form on first application, solver construction or access to `.plan`. Other compositions are evaluated as an operator chain, which may require more intermediate storage or work; `plan.contraction` is then
`"chained"` or `plan.executor` is `"chain"`. The planner's rules and every
field of the plan are in {doc}`../developer-guide/internals/encoding`.

:::{note}
- {doc}`../api/linop`: {func}`~bartorch.linop.concatenate`, {func}`~bartorch.linop.hstack`, {func}`~bartorch.linop.block_diag` and the operator classes.
:::

:::{tip}
- {doc}`../auto_examples/03-regularization/01-operators-and-solvers`: an operator written in Python, composed with the SENSE operator, and its adjoint checked.
:::
