# Contributing to the documentation

## Build and preview

From a repository checkout, with Julia 1.12:

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
python3 -m http.server 8000 --directory docs/build
```

Open `http://localhost:8000/`. Local builds use `.html` links; CI builds use
directory-style URLs for GitHub Pages. The source is `docs/src`, and generated
HTML and environment manifests are ignored by git.

User-facing guides live under `docs/src`; public function documentation lives
in Julia docstrings and is included by `api.md`. Keep executable examples in
`docs/examples` and check their preparation in a CPU doctest. GPU examples
have a clearly marked manual execution command and should be checked on a
CUDA machine such as Penzias before release.

Doctest failures, unresolved internal links and missing exported docstrings
fail the documentation build. Do not replace a failure with a disabled check;
update the example or the documentation to match the supported behavior.

## GitHub Actions and Pages

The `Documentation` workflow builds on pull requests, pushes to `main`, and
manual dispatches. Every successful build uploads an HTML artifact for review.
Only `main` builds proceed to GitHub Pages deployment.

In repository **Settings > Pages**, set the publishing source to **GitHub
Actions**. The workflow uses the standard Pages artifact and OIDC deployment,
with `pages: write` and `id-token: write` restricted to the deployment job.
It uses the repository's automatic GitHub Actions token; no deploy key is
required. The published site tracks `main` at
`https://yuya-nagano-ou.github.io/Scanvolver.jl/`.

For setup details, see [GitHub's custom Pages workflow guide](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)
and the [Documenter manual](https://documenter.juliadocs.org/stable/).
