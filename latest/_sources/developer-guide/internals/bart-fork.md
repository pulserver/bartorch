# BART fork

BART is developed at [codeberg.org/mrirecon/bart](https://codeberg.org/mrirecon/bart),
which is the canonical upstream; the GitHub repository `mrirecon/bart` is an
archived mirror and is not used.  bartorch builds BART from
[pulserver/bart](https://github.com/pulserver/bart), an integration fork that preserves upstream history, branches and tags, with a separate downstream patch series.  The submodule `external/bart` pins a revision of
that fork.

## Branches

| Branch | Contents |
| --- | --- |
| `master` | Upstream `master`, fast-forwarded weekly; no downstream commits |
| `downstream` | `master` plus the patch stack; the default branch, and the branch the submodule follows |
| Other upstream branches | Copied from Codeberg as they are, for reference |

Upstream tags are copied without modification. The fork also maintains two tag types:
`downstream-YYYYMMDD`, the patch stack as it stood before a sync, and
`github-mirror-final`, the last commit of the archived GitHub mirror, which is
Codeberg's `v1.0.00` with a README change and exists only there.

The fork's clone uses two remotes:

```bash
git clone https://github.com/pulserver/bart.git
cd bart
git remote add upstream https://codeberg.org/mrirecon/bart.git
git fetch upstream --tags
```

## Patch scope

A downstream patch is a generic change to BART: a portability fix, or an integration hook for embedding or extending BART. Each patch consists of one self-contained commit or a short commit series with an explicit rationale.  Where practical, such a change is also proposed
upstream on Codeberg; remove the downstream patch at synchronization once upstream includes the fix.

bartorch's own implementation stays in this repository: the C ABI, the
FINUFFT, cuFINUFFT and cuFFTDx substitutions, the FFT and BLAS/LAPACK tables,
and everything that refers to PyTorch or Python.  These are compiled in place
of BART's translation units, as `AGENTS.md` lists, not written into the fork.

## Synchronisation with Codeberg

The fork's *Upstream sync* workflow fast-forwards `master` to Codeberg's
`master` every week and carries over Codeberg's new tags; without force-updating refs or modifying `downstream`.  When `downstream` no longer contains `master`, it
opens one issue in the fork, *Sync downstream with current Codeberg master*,
and closes it once the patch stack has been rebased.

Rebase `downstream` manually onto `master` to keep the patches on top of unmodified upstream history rather than accumulating merge commits.  The
procedure, and what the workflow checks, are in the fork's
[`.github/sync/README.md`](https://github.com/pulserver/bart/blob/downstream/.github/sync/README.md).
Every conflict in the rebase is resolved explicitly, a patch that upstream has
made redundant is dropped, and a `downstream-YYYYMMDD` tag keeps the previous
stack, and with it every revision an earlier bartorch pinned, reachable after
`downstream` is rewritten.

Because the submodule references a specific commit, upstream synchronization and downstream rebases do not alter bartorch builds. Update the submodule separately using the procedure in {doc}`maintenance`.
