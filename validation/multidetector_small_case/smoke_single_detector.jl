# Smoke test: the existing single-detector pipeline consumes the small-case inputs.
#
#   julia --project=SCANVOLVER_WORKTREE smoke_single_detector.jl config.toml INPUT_DIR OUTPUT_DIR [DEVICE]
#
# Runs convolve_to_hdf5 once per detector (both skies, that detector's beam) and
# writes single_<name>.h5 plus smoke_summary.toml. This checks that the inputs are
# readable and give finite maps; it is not a correctness test of anything.

using Scanvolver, HDF5, TOML, CUDA

config_path, input_dir, output_dir = ARGS[1:3]
device = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 0
cfg = TOML.parsefile(config_path)
h, c = cfg["harmonics"], cfg["convolution"]
T = c["precision"] == "Float64" ? Float64 : Float32
mkpath(output_dir)

# h5py writes (sky, 3, nalm) in C order; HDF5.jl reads the reversed shape.
raw_alm = h5read(joinpath(input_dir, "sky_alm.h5"), "alm_teb")       # (nalm, 3, sky)
raw_blm = h5read(joinpath(input_dir, "beam_alm.h5"), "blm_teb")      # (nalm, 3, beam)
skies = [permutedims(raw_alm[:, :, s], (2, 1)) for s in axes(raw_alm, 3)]
beams = [permutedims(raw_blm[:, :, b], (2, 1)) for b in axes(raw_blm, 3)]

cp = ConvolutionParams(nside_output = h["nside"], lstart = 0, lstop = h["lmax"], lmax = h["lmax"],
                       numofsky = length(skies), numofbeam = 1, bnmax = h["bnmax"], κ = c["kappa"])
alm = prepare_alm(cp, skies; precision = T)

summary = Dict{String,Any}("case_id" => cfg["case_id"], "precision" => string(T),
                           "kappa" => c["kappa"], "beta_order" => c["beta_order"],
                           "rcond" => c["rcond"], "device" => device)
for (index, det) in enumerate(cfg["detector"])
    name = det["name"]
    theta, phi, psi = h5open(joinpath(input_dir, "pointings_$(name).h5")) do f
        read(f["theta"]), read(f["phi"]), read(f["psi"])
    end
    buffer = build_ring_scan_buffer(cp, phi, theta, psi)
    blm = prepare_blm(cp, [beams[index]]; precision = T)
    path = joinpath(output_dir, "single_$(name).h5")
    elapsed = @elapsed convolve_to_hdf5(cp, buffer, alm, blm; output_path = path, devices = [device],
                                        beta_order = c["beta_order"], rcond = c["rcond"],
                                        sky_ids = ["sky$(s)" for s in 1:cp.numofsky],
                                        beam_ids = [name])
    finite = zeros(Int, cp.numofsky)
    sumsq = zeros(cp.numofsky, 3)
    for ring in 1:ring_count(cp)
        m = read_ring_hdf5(path, ring)            # (sky, beam, I/Q/U, ring_pixel)
        for s in 1:cp.numofsky
            ok = vec(all(isfinite, m[s, 1, :, :]; dims = 1))
            finite[s] += count(ok)
            for k in 1:3
                sumsq[s, k] += sum(abs2, m[s, 1, k, ok])
            end
        end
    end
    summary[name] = Dict("samples" => length(theta), "seconds" => elapsed,
                         "finite_pixels_per_sky" => finite,
                         "rms_IQU_sky1" => sqrt.(sumsq[1, :] ./ finite[1]),
                         "rms_IQU_sky2" => sqrt.(sumsq[2, :] ./ finite[2]))
    println(name, ": ", summary[name])
end
open(joinpath(output_dir, "smoke_summary.toml"), "w") do io
    TOML.print(io, summary)
end
