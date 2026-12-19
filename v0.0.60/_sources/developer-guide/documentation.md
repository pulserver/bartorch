# Documentation

Documentation is part of the public interface. Terminology, definitions, units,
shapes, conventions and behavioural claims receive the same care as
implementation. The forms below serve different purposes; each rule is stated
once, under the form it governs, and a form does not take on the register of
another.

| Form | Location | Question |
| --- | --- | --- |
| API reference | `docs/api/`, docstrings | What exactly does this object do? |
| Examples | `docs/gallery/`, landing pages in `docs/examples/` | What does a representative workflow look like? |
| Explanations | `docs/explanations/` | Why does this concept or method work this way? |
| User guide | `docs/user-guide/` | How do I install and get help? |
| Technical reference | `docs/technical-reference/` | How are the formats, algorithms and numerical conventions implemented? |
| Developer guide | `docs/developer-guide/` | How is this repository developed? |

Forms link to one another and do not duplicate one another. Reference links to
explanations for theory and to examples for workflows; examples link to
reference for interface semantics and to explanations for background;
explanations link to reference for interfaces. A paragraph that answers the
wrong question for its page is moved or replaced by a link. Material that
another page owns is linked: the form of the encoding belongs to
{doc}`/explanations/encoding`, the point spread function and the normal
operator of a trajectory to {doc}`/explanations/non-cartesian`, and the rule
that a backward pass is the adjoint to
{doc}`/explanations/learned-reconstruction`.

## Writing

- Use the established term, introduced once in an explanation and used
  consistently: auxiliary variable, adjoint operator, gradient moment, sampling
  trajectory, proximal operator. A technical noun is not replaced by a clause
  describing what the object does. Project terms are in {doc}`terminology`.
- Declarative prose in complete sentences. No metaphor or personification of
  technical objects, taglines, promotional or conversational narration,
  invented terminology, vague nouns ("thing", "stuff", "piece"), "X is what Y
  does", "Reach for X", "Think of X as", or filler ("simply", "just",
  "basically", "under the hood").
- "You" appears only in the instructions of the Course and the Tours. Every
  other page is impersonal.
- Every heading, page titles included, names a concept, as a textbook heading
  does: "Coil compression", "Division of responsibility"; not "Fewer channels"
  or "What bartorch does". Course lessons keep a lesson title.
- Units, shapes, axes, normalization, coordinate systems, signs and ordering
  are part of the interface wherever they affect interpretation; state them,
  and state the difference where two representations use different ones.
  Parameter names do not imply units.
- Rendered mathematics where it specifies behaviour more precisely than prose.
  Symbols are introduced before use. Derivations belong to explanations.
- Distinguish behaviour established by the implementation, mathematical
  properties, empirical observations, literature claims, assumptions and
  recommendations. Cite primary literature for nontrivial external claims. A
  result from one example or configuration is not a general claim, and an
  estimate is not a measurement.
- Print no measured constant that is not guaranteed across releases or
  hardware; name the symbol and let the build supply the number.
- No history: no "previously", "now", "no longer", and no justification of the
  present design by the design it replaced.

## API reference

Docstrings are NumPy style and carry the public contract, not background
theory. A public object documents, where relevant: the mathematical or
computational object, the operation, parameters with their semantic meaning
(not the type or name restated), returns, shapes and batching, units,
normalization and sign conventions, a defining equation, restrictions,
differentiation behaviour and correspondence with BART's command.

The summary line classifies or describes: "Cartesian SENSE encoding operator.",
"Proximal operator of the L1 norm.", not "Coils, a Fourier transform, and the
samples that were taken." Implementation details appear when they affect
observable behaviour, numerics, differentiation or performance expectations,
and follow the mathematical definition. Notes carry what affects use and does
not fit Parameters or Returns. Every public object has Parameters, Returns and
a short executable example showing invocation, shapes or a convention that is
easier to show than describe; long workflows belong to the examples.

API navigation follows reconstruction tasks, not the implementation module graph. Use a short topic index for large namespaces, with separate pages for distinct workflows. Group configuration and result types separately from the functions that use or return them. Introduce the main entry points before intermediate or specialized routines. Compatibility wrappers must not obscure the primary reconstruction interface.

The CLI and Python APIs are separate contracts. CLI coverage does not require public Python wrappers for every BART command. Review candidate Python exports by their role in MRI reconstruction, existing integrations, and overlap with PyTorch or dedicated simulation packages. Changes to the supported Python API require a reviewed migration plan.

API pages state their subject and list objects in tables of `{obj}` links; generated object pages must remain reachable.

## Explanations

An explanation page has one purpose, and where one helps a conceptual anchor:
a figure, table or equation that carries the central idea. It begins from the
concept, not from the class hierarchy.

Layout: a TL;DR admonition (`:class: tldr`) of at most three one-line bullets under the title; an opening of two to four sentences naming the problem and what the page
derives; the physical picture, the definitions and notation, the model with
every symbol defined after its equation, a worked example, extensions and
limits, and the conventions of the package; *References*. One `note` box names
the API objects and one `tip` box the gallery example. The index is a table of the pages. The behaviours held by tests are listed in {doc}`capabilities`.

Explanations may assume scientific and mathematical literacy without assuming
the subfield, and introduce the standard terminology instead of avoiding it.
Implementation design, file layouts, tolerances and test inventories belong to
{doc}`../technical-reference/index`.

## Examples

The Course is the shortest coherent path that gives a new user the core mental
model and enough practical competence to work independently. Tours are
applications, advanced branches or specialised workflows that are not
necessary for that competence. Lesson counts follow from this and are not
targets; material moves between the two without being cut.

- **Course.** The first numbered gallery sections, read in order. A lesson
  picks up from the previous one, lists learning objectives, links its
  neighbours, and ends with an "Exercise" section that varies one parameter.
  The last lesson points to the Tours. The Course and the Tours talk to the reader as "you", and no other page does,
  mental model first, then the code that builds it one piece at a time.
  `docs/gallery/01-basics/02-from-kspace-to-image.py` is the model.
- **Tours.** The sections after the Course. Each opens with its objective and a
  **Prerequisites** line naming the lessons it assumes, and has no previous or
  next reference.

`docs/examples/index.md` introduces the Course and the Tours and links their
pages without repeating their tables; `course.md` and `tours.md` carry the tables, one numbered table for the
Course and one headed table per Tour group with the packages the group needs,
and the hidden toctrees over the example pages. `tests/test_docs.py` holds all
three to `GALLERY_SECTIONS` in `docs/conf.py`.

An example is not a conversational tutorial: code, figures and results
dominate. Prose states the objective, the background this example needs, and
decisions that are scientific, numerical or specific to the library: why a
model, solver or regularizer is appropriate, parameter values that materially
affect the result, conventions, non-obvious preprocessing, assumptions, and
what a figure demonstrates. Imports, assignments, constructor calls and
plotting are not narrated, and coherent code is not split into blocks to make
room for prose. Comments explain a non-obvious choice, not the next line.
Figures answer a question, carry labels and units, and are interpreted
conservatively with a concrete observation. Each page names the courses and
explanations it relies on.

Figures take typography, canvas and colours from `docs/gallery_style.py`; a
script sets no font size or DPI. A complex image is drawn with
`gallery_style.domain` and keyed with `gallery_style.phase_bar`, as one figure
and not as separate magnitude and phase figures. Code that is not about this
library goes between `# sphinx_gallery_start_ignore` and
`# sphinx_gallery_end_ignore`; anything a reader would type stays visible.

Every example carries an **Open in Colab** badge, inserted by `docs/colab.py`.
The notebook it opens starts with a note and a `%pip install` of bartorch and
the packages the example imports; a section whose examples import more than the
common set lists them in `SECTION_PACKAGES` there.

The Course also points to the sister documentation:
[BlochSim](https://pulserver.github.io/blochsim/latest/),
[pypulseqpp](https://pulserver.github.io/pypulseqpp/stable/) and
[pulserver](https://pulserver.github.io/pulserver/stable/).

## User and developer guides

The user guide is one page: supported platforms, installation from wheels and
getting help, with nothing conceptual. A guide states prerequisites, gives a
reliable procedure, explains non-obvious choices, and links to explanations
and reference instead of reproducing derivations. Developer pages explain
current design rationale where it helps a maintainer; abandoned alternatives
and change history belong to issues, release notes and the repository history.
Detail the companion paper leaves out lives in the explanations and the
developer-guide internals.

## Revision and review

Maintenance is semantic editing. Identify the form and purpose of the page,
establish the behaviour from the implementation, tests, BART's sources and the
literature, keep what is precise, remove inappropriate prose instead of
substituting synonyms, and avoid unrelated churn. Existing prose is not
evidence. When documentation and implementation disagree, settle the intended
behaviour before editing.

After substantial changes, build the documentation (`./scripts/build_docs.sh`,
warnings are errors), run `tests/test_docs.py` and the doctests, inspect the
rendered pages and the sidebar, and check equations, figures, links and
cross-references. A successful build shows that the pages render, not that
they are correct.

Review questions:

- Is the page in the right form, and does it avoid repeating another page?
- Is the established term used, and are units and conventions explicit?
- Do code and results dominate an example, and does prose explain only
  consequential choices?
- Does an explanation teach the concept rather than narrate the API?
- Would removing a sentence lose scientific, mathematical, interface or
  procedural information? If not, remove it.

When accessibility and terminology conflict, keep the standard terminology and
explain it better.
