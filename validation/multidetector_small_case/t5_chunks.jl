# T5: accumulate scan moments and mapmaking statistics over time chunks.
#
#   julia --project=WORKTREE t5_chunks.jl config.toml INPUT_DIR OUTPUT_DIR [DEVICE]
#
# The on-the-fly path sees each pixel's samples in time chunks. With the existing
# hit-averaged moments H_c of chunk c, the pixel's moment sum is S = sum_c N_c H_c,
# and the moment of the whole stream is S / N. For every detector this script
# splits the time stream in several ways, accumulates S and the mapmaking
# statistics (N, sum e^{2i psi}, sum e^{4i psi}) ring by ring in the compute
# precision, and compares them with the unsplit stream.
#
# Moments can be close to zero, so the error is absolute in hit-averaged units:
#   err = max over pixels p and moment entries of |S - S_ref| / N_p.
# Every entry of a hit-averaged moment has modulus <= 1 (Chebyshev values and
# phases), so err is relative to the largest possible entry.
# Checks (expected outcomes; the process exits 1 if one differs):
#   Float64 splits vs Float64 unsplit                <= t5_moment_rel_float64
#   N exact; psi sums vs unsplit (Float64)           <= t5_moment_rel_float64
#   Float32 splits vs the Float64 truth              <= t5_float32_max_ratio_to_unsplit
#                                                       x (Float32 unsplit vs the Float64 truth)
#   fault: one chunk dropped (Float64)               must fail
# The "Float64 truth" for Float32 is computed with the Float32 plan's beta_max
# (Codex review of f1a7a4e): automatic_scan_plan widens beta_max by a
# precision-dependent margin, so the automatic Float32 and Float64 plans expand the
# moments in different Chebyshev bases and their raw difference is not a precision
# error. The basis change alone is reported as `basis_change_only`.
# The Float32 rule (chunking no less accurate than the existing single pass) is a
# regression condition, not a statement that Float32 is accurate enough for maps.

using Scanvolver, CUDA, HDF5, TOML, Random

const SV = Scanvolver

config_path, input_dir, output_dir = ARGS[1:3]
device = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 0
CUDA.device!(device)
cfg = TOML.parsefile(config_path)
h, c, tol = cfg["harmonics"], cfg["convolution"], cfg["tolerance"]
names = [d["name"] for d in cfg["detector"]]
mkpath(output_dir)
summary_path = joinpath(output_dir, "t5_summary.toml")
ispath(summary_path) && error("refusing to overwrite $summary_path")

cp = ConvolutionParams(nside_output = h["nside"], lstart = 0, lstop = h["lmax"], lmax = h["lmax"],
                       numofsky = 1, numofbeam = 1, bnmax = h["bnmax"], κ = c["kappa"])
plans = Dict(T => automatic_scan_plan(cp; beta_order = c["beta_order"], precision = T) for T in (Float64, Float32))
fraction, _ = SV.resolve_memory_fraction(:auto)
plan32 = plans[Float32]
plan64_on32 = ScanMomentPlan(kappa = plan32.kappa, nmax = plan32.nmax, beta_order = plan32.beta_order,
                             beta_max = Float64(plan32.beta_max), precision = Float64)
limit64 = Float64(tol["t5_moment_rel_float64"])
ratio32 = Float64(tol["t5_float32_max_ratio_to_unsplit"])

"""Chunk ranges of 1:n for each split. `uneven` starts with chunks of 1 and 2 samples."""
function splits(n)
    equal(k) = [((i - 1) * n ÷ k + 1):(i * n ÷ k) for i in 1:k]
    rng = Xoshiro(20261201)
    edges = sort!(unique!(vcat([1, 2, 4], rand(rng, 5:n, 14), [n + 1])))
    return Dict("equal_6" => equal(6), "equal_60" => equal(60),
                "uneven_17" => [edges[i]:(edges[i + 1] - 1) for i in 1:(length(edges) - 1)])
end

"""Hit positions, hit-averaged moments, hits and psi sums of one ring of one buffer."""
function ring_part(plan, buffer, geometry)
    active, angles = make_ring_angles(cp, geometry, buffer)
    active === nothing && return nothing
    try
        device_moments = scan_moments_gpu(plan, angles; method = :gemm, memory_fraction = fraction)
        moments = Array(device_moments)
        CUDA.unsafe_free!(device_moments)
        return (positions = Int.(Array(active.positions)), moments, hits = [a.num for a in angles],
                e2 = [sum(cis(2ψ) for ψ in a.ψ) for a in angles], e4 = [sum(cis(4ψ) for ψ in a.ψ) for a in angles])
    finally
        CUDA.unsafe_free!(active.positions)
    end
end

"""Accumulate S = sum_c N_c H_c (precision T) and the statistics over the full ring positions."""
function accumulate(parts, positions, T)
    S = nothing
    hits = zeros(Int, length(positions))
    e2 = zeros(ComplexF64, length(positions))
    e4 = zeros(ComplexF64, length(positions))
    for part in parts
        part === nothing && continue
        slot = searchsortedfirst.(Ref(positions), part.positions)
        all(positions[slot] .== part.positions) || error("chunk pixel outside the full ring set")
        S === nothing && (S = zeros(Complex{T}, size(part.moments)[1:4]..., length(positions)))
        @views S[:, :, :, :, slot] .+= Complex{T}.(reshape(part.hits, 1, 1, 1, 1, :)) .* part.moments
        hits[slot] .+= part.hits
        e2[slot] .+= part.e2
        e4[slot] .+= part.e4
    end
    return (; S, hits, e2, e4)
end

hit_normalized(x, y, hits) = maximum(abs.(ComplexF64.(x) .- ComplexF64.(y)) ./ reshape(hits, 1, 1, 1, 1, :))

results = Dict{String,Any}()
worst = Dict{String,Float64}()
note!(key, value) = (worst[key] = max(get(worst, key, 0.0), value))
started = time()
for name in names
    theta, phi, psi = h5open(joinpath(input_dir, "pointings_$(name).h5")) do f
        read(f["theta"]), read(f["phi"]), read(f["psi"])
    end
    full = build_ring_scan_buffer(cp, phi, theta, psi)
    chunked = Dict(label => [build_ring_scan_buffer(cp, phi[r], theta[r], psi[r]) for r in ranges]
                   for (label, ranges) in splits(length(theta)))
    for ring in 1:ring_count(cp)
        geometry = ring_geometry(cp, ring)
        whole = Dict(T => ring_part(plans[T], full, geometry) for T in (Float64, Float32))
        whole[Float64] === nothing && continue
        positions = whole[Float64].positions
        hits = whole[Float64].hits
        truth = accumulate([whole[Float64]], positions, Float64)
        truth32 = accumulate([ring_part(plan64_on32, full, geometry)], positions, Float64)
        whole32 = accumulate([whole[Float32]], positions, Float32)
        note!("$(name)/basis_change_only", hit_normalized(truth32.S, truth.S, hits))
        note!("$(name)/Float32/unsplit_vs_Float64_truth", hit_normalized(whole32.S, truth32.S, hits))
        for (label, buffers) in chunked
            for T in (Float64, Float32)
                parts = [ring_part(plans[T], b, geometry) for b in buffers]
                acc = accumulate(parts, positions, T)
                acc.hits == hits || error("$(name) $(label) ring $(ring): hit counts differ")
                reference = T === Float64 ? truth : whole32
                note!("$(name)/$(T)/$(label)/moments", hit_normalized(acc.S, reference.S, hits))
                if T === Float64
                    note!("$(name)/Float64/$(label)/psi_sums",
                          max(maximum(abs.(acc.e2 .- truth.e2) ./ hits), maximum(abs.(acc.e4 .- truth.e4) ./ hits)))
                    # Fault: drop the last non-empty chunk of this ring; must be detected.
                    k = findlast(!isnothing, parts)
                    if k !== nothing && count(!isnothing, parts) > 1
                        dropped = accumulate([p for (i, p) in enumerate(parts) if i != k], positions, T)
                        note!("$(name)/Float64/$(label)/fault_drop_one_chunk",
                              hit_normalized(dropped.S, truth.S, hits))
                    end
                else
                    note!("$(name)/Float32/$(label)/vs_Float64_truth", hit_normalized(acc.S, truth32.S, hits))
                end
            end
        end
    end
end
seconds = time() - started

checks = Dict{String,Any}()
reported = Dict{String,Any}()
for (key, value) in worst
    name = first(split(key, "/"))
    if occursin("/Float64/", key)
        fault = endswith(key, "fault_drop_one_chunk")
        checks[key] = Dict("max_hit_normalized_error" => value, "limit" => limit64,
                           "pass" => value <= limit64, "expected_pass" => !fault)
    elseif endswith(key, "/vs_Float64_truth")
        limit = ratio32 * worst["$(name)/Float32/unsplit_vs_Float64_truth"]
        checks[key] = Dict("max_hit_normalized_error" => value, "limit" => limit,
                           "limit_rule" => "ratio x Float32 unsplit vs the Float64 truth",
                           "pass" => value <= limit, "expected_pass" => true)
    else
        reported[key] = value    # Float32 unsplit vs truth; Float32 splits vs Float32 unsplit
    end
end
as_expected = all(v["pass"] == v["expected_pass"] for v in values(checks))
summary = Dict{String,Any}(
    "case_id" => cfg["case_id"], "kappa" => c["kappa"], "beta_order" => c["beta_order"],
    "method" => "gemm", "device" => device, "seconds" => seconds,
    "beta_max_float64_plan" => Float64(plans[Float64].beta_max), "beta_max_float32_plan" => Float64(plan32.beta_max),
    "float32_truth" => "Float64 moments with the Float32 plan's beta_max",
    "splits" => Dict(k => length(v) for (k, v) in splits(10^7)), "as_expected" => as_expected,
    "checks" => checks, "reported" => reported,
)
open(summary_path, "w") do io
    TOML.print(io, summary)
end
TOML.print(stdout, summary)
if !as_expected
    println(stderr, "T5: unexpected outcome: ",
            join(sort([k for (k, v) in checks if v["pass"] != v["expected_pass"]]), ", "))
    exit(1)
end
