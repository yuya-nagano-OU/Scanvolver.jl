# Claude review: run Codex final commit (2f832a5) on the T1 case, k8_b8 and k16_b16.
using CUDA, Falcons, Scanvolver, TOML
cfg0 = TOML.parsefile("/home/penzias/scanvolver_multidet_small_case_20261201/validation/multidetector_small_case/config.toml")
inputs = "/home/penzias/scanvolver_multidet_small_case_results_20261201/inputs"
out = ARGS[1]
for (k, b) in ((8, 8), (16, 16))
    cfg = deepcopy(cfg0)
    cfg["convolution"]["kappa"] = k
    cfg["convolution"]["beta_order"] = b
    dir = joinpath(out, "k$(k)_b$(b)")
    CUDA.device!(0)
    s = convolve_pointing_to_hdf5(cfg, inputs, dir; band_rings=16, coverage_block=32, sky_batch_size=2)
    println("k$(k)_b$(b) complete=", s["complete"], " hits=", s["counts"]["selected_hits"],
            " valid=", s["valid_pixels"], " wall=", round(s["wall_seconds"]; digits=1))
end
