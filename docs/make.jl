using Documenter
using Scanvolver

include("examples/hwp_workflow.jl")
DocMeta.setdocmeta!(Scanvolver, :DocTestSetup,
    :(using Scanvolver; using Main.ScanvolverDocsExample); recursive=true)

makedocs(
    root=@__DIR__,
    modules=[Scanvolver],
    sitename="Scanvolver.jl",
    authors="Scanvolver contributors",
    repo=Documenter.Remotes.GitHub("yuya-nagano-OU", "Scanvolver.jl"),
    doctest=true,
    checkdocs=:exports,
    format=Documenter.HTML(
        prettyurls=get(ENV, "CI", "false") == "true",
        canonical="https://yuya-nagano-ou.github.io/Scanvolver.jl/",
        edit_link="main",
    ),
    pages=[
        "Home" => "index.md",
        "Getting started" => "getting_started.md",
        "User guide" => [
            "Inputs and conventions" => "man/inputs.md",
            "HWP convolution" => "man/hwp_convolution.md",
            "Skies and detector groups" => "man/detectors.md",
            "Matched Q/U detector pairs" => "man/detector_pairs.md",
            "GPU on-the-fly pointing" => "man/gpu_pointing.md",
            "Choosing kappa" => "man/kappa_estimation.md",
            "HDF5 output and runtime options" => "man/hdf5_output.md",
        ],
        "Validation" => "validation.md",
        "API reference" => "api.md",
        "Contributing to the docs" => "contributing.md",
    ],
)
