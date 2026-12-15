# Encoding operators

The encoding operator $A$ maps the estimated image to the samples the
scanner acquired, and every assembled reconstruction starts from one. The
standard encodings are built with a constructor, extended with diagonals, sums
and user-defined operators, and handed to a solver or to autograd as one BART
operator.

```{image} ../_static/encoding.svg
:class: only-light
:alt: The image or its coefficients x[a] is multiplied by the image-side factor I, transformed by T, multiplied by the k-space-side factor O, and summed over a to give the samples y
:width: 100%
```

```{image} ../_static/encoding-dark.svg
:class: only-dark
:alt: The image or its coefficients x[a] is multiplied by the image-side factor I, transformed by T, multiplied by the k-space-side factor O, and summed over a to give the samples y
:width: 100%
```

## Signal equation

The scanner measures samples of the Fourier transform of the transverse
magnetization $x(r)$, the image, at the k-space positions $k$ that the
gradients select: $y(k) = \int x(r)\, e^{-2\pi i\, k\cdot r}\,\mathrm{d}r$. A
receive array of $C$ coils weights the image by the complex sensitivity
$S_c(r)$ of each coil before the transform, and each coil adds noise, so
coil $c$ records $y_c(k) = \int S_c(r)\, x(r)\, e^{-2\pi i\, k\cdot r}\,\mathrm{d}r + \varepsilon_c(k)$.
On a Cartesian grid the transform is an FFT $F$, and an acquisition that
omits phase-encoding lines applies a sampling pattern $P$ that keeps the
acquired samples. Reconstruction inverts this model, $y = P F S x + \varepsilon$.
Omitting lines shortens the scan by roughly the acceleration factor, and the
omitted lines alias the image: the coil sensitivities differ between the voxels
that alias onto one another, which is what allows the inversion. The operator is
never stored as a matrix; a solver only needs to apply it and its adjoint.

## Encoding form

For coil $c$, frame $t$ and sample $k$,

$$
y[c, t, k] = \sum_a O[a, t](k)\; T_t\!\left( I[c, a, t](r)\, x[a](r) \right)\!(k).
$$

$I$ holds the coil sensitivities and any spatial weight; $T$ is the FFT, the
NUFFT or the wave transform;[^wave] $O$ holds the sampling pattern, density
weights, a subspace basis[^tamir] or a sample weight; the sum over $a$ runs over
subspace coefficients, time segments[^sutton] or slices. With $I = S$, $T = F$,
$O = P$ and one term this is SENSE, $A = PFS$.[^pruessmann] Each application
is one call into the library, and the coil images are never held for all coils
at once.

## Operator algebra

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

## Normal operator

A solver applies $A^H A$ once per iteration. On a grid with a pattern it is
$\sum_c \overline{S_c} F^H P F S_c$, with a subspace kernel
$K_{aa'} = \sum_t \overline{\Phi_{at}} \Phi_{a't} P_t$ computed once. Along a
trajectory the transform's own normal is a convolution with a point spread
function ({doc}`non-cartesian`). `plan.normal` names which applies:
`"kernel"`, `"transform"`, or `"applications"`, the forward followed by the
adjoint.

:::{note}
- {doc}`../api/linop`: every operator and combinator.
:::

:::{tip}
- {doc}`../auto_examples/03-regularization/02-operators-and-solvers`: the SENSE operator built by hand, its adjoint checked, and an operator written in Python.
- {doc}`../auto_examples/07-tours/05-spiral-deblurring`: off-resonance correction of a spiral scan with {func}`~bartorch.linop.FieldCorrected`.
- {doc}`../auto_examples/08-workflows/02-subspace-t1-mapping`: a subspace encoding along a radial trajectory, and its plan.
:::

## References

[^pruessmann]: Pruessmann KP, Weiger M, Scheidegger MB, Boesiger P. SENSE: sensitivity encoding for fast MRI. *Magn Reson Med* 42(5):952–962 (1999). [doi:10.1002/(SICI)1522-2594(199911)42:5\<952::AID-MRM16\>3.0.CO;2-S](https://doi.org/10.1002/(SICI)1522-2594(199911)42:5%3C952::AID-MRM16%3E3.0.CO;2-S)

[^wave]: Bilgic B, Gagoski BA, Cauley SF, Fan AP, Polimeni JR, Grant PE, Wald LL, Setsompop K. Wave-CAIPI for highly accelerated 3D imaging. *Magn Reson Med* 73(6):2152–2162 (2015). [doi:10.1002/mrm.25347](https://doi.org/10.1002/mrm.25347)

[^tamir]: Tamir JI, Uecker M, Chen W, Lai P, Alley MT, Vasanawala SS, Lustig M. T2 shuffling: sharp, multicontrast, volumetric fast spin-echo imaging. *Magn Reson Med* 77(1):180–195 (2017). [doi:10.1002/mrm.26102](https://doi.org/10.1002/mrm.26102)

[^sutton]: Sutton BP, Noll DC, Fessler JA. Fast, iterative image reconstruction for MRI in the presence of field inhomogeneities. *IEEE Trans Med Imaging* 22(2):178–188 (2003). [doi:10.1109/TMI.2002.808360](https://doi.org/10.1109/TMI.2002.808360)
