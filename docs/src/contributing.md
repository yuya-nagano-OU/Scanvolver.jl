# Contributing to the documentation

## Build and preview

From a repository checkout, with Julia 1.12:

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
python3 -m http.server 8000 --directory docs/build
```

Open `http://localhost:8000/`. Local builds use `.html` links (setting
`CI=true` switches to directory-style URLs). The source is `docs/src`, and
generated HTML and environment manifests are ignored by git.

User-facing guides live under `docs/src`; public function documentation lives
in Julia docstrings and is included by `api.md`. Keep executable examples in
`docs/examples` and check their preparation in a CPU doctest. GPU examples
have a clearly marked manual execution command and should be checked on a
CUDA machine such as Penzias before release.

Doctest failures, unresolved internal links and missing exported docstrings
fail the documentation build. Do not replace a failure with a disabled check;
update the example or the documentation to match the supported behavior.

## Building and publishing

The site is not built by GitHub Actions and is not published; build it
locally with the commands above before changing the documentation. See the
[Documenter manual](https://documenter.juliadocs.org/stable/) for the build
options.
