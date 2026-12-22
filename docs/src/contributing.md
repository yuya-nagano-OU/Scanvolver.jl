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

The `Documentation` workflow (`.github/workflows/documentation.yml`) builds the
site on GitHub Actions with the same doctests and checks as a local build.
`deploydocs` in `docs/make.jl` then publishes it to the `gh-pages` branch,
which GitHub Pages serves:

| Event | Published at |
|:---|:---|
| Pull request | Nothing; the build and doctests must pass |
| Push to `main` | [`dev/`](https://yuya-nagano-ou.github.io/Scanvolver.jl/dev/) |
| Push of a tag `vX.Y.Z` | `vX.Y.Z/`, and [`stable/`](https://yuya-nagano-ou.github.io/Scanvolver.jl/stable/) points at the newest release |

GitHub Pages must serve the `gh-pages` branch (Settings → Pages → Deploy from a
branch → `gh-pages`, `/ (root)`); the first deployment creates that branch.
Before tagging a release, set `version` in `Project.toml` to the tag. See the
[Documenter manual](https://documenter.juliadocs.org/stable/) for the build and
deployment options.
