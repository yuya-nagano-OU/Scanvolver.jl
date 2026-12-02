# Claude review of Codex P2 (a85e866): HWP-free on-the-fly runs of the T1 case.
#
#   julia --project=GEOMETRY_ENV run_otf.jl CONFIG INPUT_DIR OUTPUT_DIR DEVICE SPEC...
#
# SPEC is k<kappa>_b<beta_order>, optionally with _ungrouped (group_beams=false).
using CUDA, Falcons, Scanvolver, TOML

config_path, inputs, out = ARGS[1:3]
device = parse(Int, ARGS[4])
cfg0 = TOML.parsefile(config_path)
mkpath(out)
for spec in ARGS[5:end]
    m = match(r"^k(\d+)_b(\d+)(_ungrouped)?$", spec)
    m === nothing && error("bad spec $spec")
    cfg = deepcopy(cfg0)
    cfg["convolution"]["kappa"] = parse(Int, m[1])
    cfg["convolution"]["beta_order"] = parse(Int, m[2])
    CUDA.device!(device)
    s = convolve_pointing_to_hdf5(cfg, inputs, joinpath(out, spec); band_rings=16, coverage_block=32,
                                  sky_batch_size=2, group_beams=m[3] === nothing)
    c = s["counts"]
    println(spec, " complete=", s["complete"], " hits=", c["selected_hits"], " valid=", s["valid_pixels"],
            " operator_builds=", c["operator_builds"], " hit_checks=", c["hit_checks"],
            " groups=", s["detector_groups"], " wall=", round(s["wall_seconds"]; digits=1))
    flush(stdout)
end
