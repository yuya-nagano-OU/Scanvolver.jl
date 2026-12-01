# T2a: algebraic check of the multi-detector combination on the small case.
#
#   julia --project=WORKTREE t2a_algebra.jl config.toml INPUT_DIR SMOKE_DIR OUTPUT_DIR [DEVICE]
#
# Builds the detector-combined (I, Q, U) maps in two ways that must agree to rounding:
#   route A  sum after contraction: the hit-averaged accumulators <S>, <S e^{2i psi}>
#            of the existing ring pipeline, per detector, rescaled by w_d N_dp,
#            summed on the union of hit pixels and solved;
#   route B  sum before contraction: per-detector effective beams E_d rescaled by
#            w_d N_dp and summed into E_sum on the union of hit pixels, then
#            contracted with every sky once (the structure of the planned E_sum path).
# Both use one solve: ring_stokes's 3x3 system with weighted h2 = <e^{2i psi}>,
# h4 = <e^{4i psi}> and the same rcond rule.
# Independent checks of the weighting and of that solve:
#   same-beam  beam A on both detectors; routes A and B against route C, one
#              unmodified convolve_to_hdf5 run on the merged scan in which every
#              detector's samples are replicated in proportion to its weight;
#   single     pixels seen by one detector only, against that detector's smoke map.
# Package code is called, never modified. Internal helpers are the ones the
# HDF5 pipeline itself uses for one ring.
#
# Negative control: a sixth argument `hit-agnostic` combines the detectors with
# w_d alone (hit-averaged quantities averaged over detectors, as the current
# detector_groups path does for co-pointed detectors). Routes A and B then still
# agree with each other and with the single-detector maps, but must disagree
# with route C wherever both detectors hit a pixel with different hit counts.
#
# Every check has an expected outcome for the mode, including two comparator
# self-tests that must fail (single-element mask faults). The summary is written
# first; the process then exits with status 1 if any outcome differs.

using Scanvolver, CUDA, HDF5, TOML, LinearAlgebra

const SV = Scanvolver
const T = Float64
const L_TILE = 8

config_path, input_dir, smoke_dir, output_dir = ARGS[1:4]
device = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 0
mode = length(ARGS) >= 6 ? ARGS[6] : "hit-weighted"
mode in ("hit-weighted", "hit-agnostic") || error("unknown mode $mode")
const HIT_AGNOSTIC = mode == "hit-agnostic"
CUDA.device!(device)
cfg = TOML.parsefile(config_path)
h, c, tol = cfg["harmonics"], cfg["convolution"], cfg["tolerance"]
c["precision"] == "Float64" || error("T2a runs in Float64")
dets = cfg["detector"]
ndet = length(dets)
names = [d["name"] for d in dets]
weights = [Float64(d["weight"]) for d in dets]
rcond = Float64(c["rcond"])
mkpath(output_dir)
paths = (maps = joinpath(output_dir, "t2a_maps.h5"), route_c = joinpath(output_dir, "route_c_same_beam.h5"),
         summary = joinpath(output_dir, "t2a_summary.toml"))
foreach(p -> ispath(p) && error("refusing to overwrite $p"), paths)

raw_alm = h5read(joinpath(input_dir, "sky_alm.h5"), "alm_teb")    # (nalm, 3, sky)
raw_blm = h5read(joinpath(input_dir, "beam_alm.h5"), "blm_teb")   # (nalm, 3, beam)
skies = [permutedims(raw_alm[:, :, s], (2, 1)) for s in axes(raw_alm, 3)]
beams = [permutedims(raw_blm[:, :, b], (2, 1)) for b in axes(raw_blm, 3)]
nsky = length(skies)

cp = ConvolutionParams(nside_output = h["nside"], lstart = 0, lstop = h["lmax"], lmax = h["lmax"],
                       numofsky = nsky, numofbeam = 1, bnmax = h["bnmax"], κ = c["kappa"])
npix = 12 * cp.nside_output^2
alm = prepare_alm(cp, skies; precision = T)
blms = [prepare_blm(cp, [beams[d]]; precision = T) for d in 1:ndet]
plan = automatic_scan_plan(cp; beta_order = c["beta_order"], precision = T)
table = build_wigner_chebyshev_table_cpu(cp, plan)
context = SV.prepare_context(cp, alm, table, device, T)
fraction, _ = SV.resolve_memory_fraction(:auto)

pointings = map(names) do name
    h5open(joinpath(input_dir, "pointings_$(name).h5")) do f
        (theta = read(f["theta"]), phi = read(f["phi"]), psi = read(f["psi"]))
    end
end
buffers = [build_ring_scan_buffer(cp, p.phi, p.theta, p.psi) for p in pointings]
configs = (distinct = [blms[d] for d in 1:ndet], same = [blms[1] for _ in 1:ndet])

"""Per-detector data of one ring: hit positions, hit counts, psi sums and mean moments."""
function detector_ring(d, geometry, ring)
    active, angles = make_ring_angles(cp, geometry, buffers[d])
    active === nothing && return nothing
    SV.check_beta(angles, plan, ring)
    moment = only(SV._pipeline_moments(plan, angles, blms[d]; method = :gemm, memory_fraction = fraction))
    return (; active, positions = Int.(Array(active.positions)), hits = [a.num for a in angles],
            h2 = [sum(cis(2ψ) for ψ in a.ψ) for a in angles],
            h4 = [sum(cis(4ψ) for ψ in a.ψ) for a in angles], moment)
end

function combine_ring(ring)
    geometry = ring_geometry(cp, ring)
    per = [detector_ring(d, geometry, ring) for d in 1:ndet]
    present = [d for d in 1:ndet if per[d] !== nothing]
    isempty(present) && return nothing
    union = sort!(unique!(reduce(vcat, [per[d].positions for d in present])))
    P = length(union)
    slot = Dict(d => searchsortedfirst.(Ref(union), per[d].positions) for d in present)
    # Factor that turns a hit-averaged quantity of detector d into its share of the sum.
    scale = Dict(d => HIT_AGNOSTIC ? fill(weights[d], length(per[d].hits)) : weights[d] .* per[d].hits
                 for d in present)
    union_active = ActiveRingPixels(Int32.(union), geometry.pixel_count)
    acc_a = Dict(k => Dict(d => CUDA.zeros(Complex{T}, nsky, 1, length(per[d].positions), 2) for d in present)
                 for k in keys(configs))
    acc_b = Dict(k => CUDA.zeros(Complex{T}, nsky, 1, P, 2) for k in keys(configs))
    ringd = ringd_blocks_recursion_gpu!(context.ringd, cp, geometry.theta)
    plan_cache = SV._SkyRingFFTPlanCache()
    try
        for l_first in cp.lstart:L_TILE:cp.lstop
            l_last = min(l_first + L_TILE - 1, cp.lstop)
            sky = build_sky_ring_gpu(cp, ringd, context.alm, geometry.phi_pixels, l_first, l_last;
                                     plan_cache = plan_cache)
            union_sky = select_active_sky_ring_gpu(sky, union_active)
            det_sky = Dict(d => select_active_sky_ring_gpu(sky, per[d].active) for d in present)
            kernels = Dict(d => build_effective_kernel_gpu(context.table, per[d].moment, l_first, l_last)
                           for d in present)
            for (key, beam_list) in pairs(configs)
                e_sum = nothing
                for d in present
                    effective = apply_beams_gemm_gpu(context.table, kernels[d], beam_list[d], l_first, l_last)
                    accumulate_convolution_tile_gemm_gpu!(acc_a[key][d], det_sky[d], effective)
                    host = Array(effective)                  # (term, beam, pixel, scan weight)
                    CUDA.unsafe_free!(effective)
                    e_sum === nothing && (e_sum = zeros(eltype(host), size(host, 1), size(host, 2), P, 2))
                    @views e_sum[:, :, slot[d], :] .+= host .* reshape(scale[d], 1, 1, :, 1)
                end
                device_sum = CuArray(e_sum)
                accumulate_convolution_tile_gemm_gpu!(acc_b[key], union_sky, device_sum)
                CUDA.unsafe_free!(device_sum)
            end
            foreach(CUDA.unsafe_free!, values(kernels))
            foreach(d -> free_active_sky_ring!(det_sky[d], sky), present)
            free_active_sky_ring!(union_sky, sky)
            CUDA.unsafe_free!(sky)
        end
    finally
        CUDA.synchronize()
        SV._release_sky_ring_fft_plans!(plan_cache)
    end

    weight_sum = zeros(P)
    h2 = zeros(ComplexF64, P)
    h4 = zeros(ComplexF64, P)
    hits = zeros(Int, P, ndet)
    for d in present
        weight_sum[slot[d]] .+= scale[d]
        # per[d].h2, h4 are sums over hits; scale / hits turns them into shares.
        h2[slot[d]] .+= scale[d] ./ per[d].hits .* per[d].h2
        h4[slot[d]] .+= scale[d] ./ per[d].hits .* per[d].h4
        hits[slot[d], d] .= per[d].hits
    end
    means = Dict{Symbol,Any}()
    for key in keys(configs)
        rhs_a = zeros(ComplexF64, nsky, P, 2)
        for d in present
            averaged = Array(acc_a[key][d])           # hit-averaged <S>, <S e^{2i psi}>
            rhs_a[:, slot[d], :] .+= averaged[:, 1, :, :] .* reshape(scale[d], 1, :, 1)
        end
        rhs_b = Array(acc_b[key])[:, 1, :, :]
        means[key] = (a = rhs_a ./ reshape(weight_sum, 1, :, 1), b = rhs_b ./ reshape(weight_sum, 1, :, 1))
    end
    foreach(CUDA.unsafe_free!, (a for k in keys(configs) for a in values(acc_a[k])))
    foreach(CUDA.unsafe_free!, values(acc_b))
    foreach(d -> (CUDA.unsafe_free!(per[d].moment); CUDA.unsafe_free!(per[d].active.positions)), present)
    CUDA.unsafe_free!(union_active.positions)
    return (; pixels = geometry.first_pixel .+ union .- 1, weight_sum, h2 = h2 ./ weight_sum,
            h4 = h4 ./ weight_sum, hits, means)
end

"""ring_stokes's per-pixel solve with weighted h2, h4. Returns (sky, IQU, pixel) and 1/cond."""
function solve(mean_rhs, h2, h4)
    P = length(h2)
    out = fill(NaN, nsky, 3, P)
    inverse_condition = zeros(P)
    for p in 1:P
        a, b = h2[p], h4[p]
        matrix = ComplexF64[1.0 0.5*conj(a) 0.5*a; 0.5*a 0.25 0.25*b; 0.5*conj(a) 0.25*conj(b) 0.25]
        condition = cond(matrix)
        inverse_condition[p] = isfinite(condition) ? 1 / condition : 0.0
        (!isfinite(condition) || inv(condition) <= rcond) && continue
        factorization = lu(matrix)
        for s in 1:nsky
            half_spin2 = mean_rhs[s, p, 2] / 2
            x = factorization \ ComplexF64[mean_rhs[s, p, 1], half_spin2, conj(half_spin2)]
            out[s, 1, p] = real(x[1]); out[s, 2, p] = real(x[2]); out[s, 3, p] = imag(x[2])
        end
    end
    return out, inverse_condition
end

maps = Dict(k => Dict(r => fill(NaN, nsky, 3, npix) for r in (:a, :b)) for k in keys(configs))
inverse_condition = zeros(npix)
weight_map = zeros(npix)
hit_map = zeros(Int, npix, ndet)
h2_map = zeros(ComplexF64, npix)
h4_map = zeros(ComplexF64, npix)
seconds_ab = @elapsed for ring in 1:ring_count(cp)
    r = combine_ring(ring)
    r === nothing && continue
    for key in keys(configs), route in (:a, :b)
        stokes, ic = solve(getfield(r.means[key], route), r.h2, r.h4)
        maps[key][route][:, :, r.pixels] = stokes
        inverse_condition[r.pixels] = ic
    end
    weight_map[r.pixels] = r.weight_sum
    hit_map[r.pixels, :] = r.hits
    h2_map[r.pixels] = r.h2
    h4_map[r.pixels] = r.h4
end
println("routes A and B: $(round(seconds_ab; digits = 1)) s")

# Route C: merged scan, samples replicated in proportion to the weights, beam A.
k = findfirst(k -> all(w -> isinteger(k * w), weights), 1:1000)
k === nothing && error("weights are not commensurate enough for replication")
replication = Int.(k .* weights)
merged = [reduce(vcat, [repeat(getfield(p, f), r) for (p, r) in zip(pointings, replication)])
          for f in (:phi, :theta, :psi)]
buffer_c = build_ring_scan_buffer(cp, merged...)
merged = nothing
seconds_c = @elapsed convolve_to_hdf5(cp, buffer_c, alm, blms[1]; output_path = paths.route_c,
                                      devices = [device], beta_order = c["beta_order"], rcond = rcond,
                                      sky_ids = ["sky$(s)" for s in 1:nsky], beam_ids = [names[1]])
println("route C: $(round(seconds_c; digits = 1)) s, replication $(replication)")

function read_full(path)
    full = fill(NaN, nsky, 3, npix)
    for ring in 1:ring_count(cp)
        geometry = ring_geometry(cp, ring)
        ring_map = read_ring_hdf5(path, ring)                        # (sky, beam, IQU, ring pixel)
        full[:, :, geometry.first_pixel:(geometry.first_pixel + geometry.pixel_count - 1)] = ring_map[:, 1, :, :]
    end
    return full
end
route_c = read_full(paths.route_c)
smoke = [read_full(joinpath(smoke_dir, "single_$(name).h5")) for name in names]

band = Float64(tol["t2a_mask_rcond_band"])
limit = Float64(tol["t2a_max_abs_over_max"])
"""
Compare x with the reference y on a pixel subset.

Rejection is per pixel, so in each map a pixel must be finite in every sky and
Stokes component or in none ("partial" pixels fail). Masks are compared per
element; a pixel whose masks differ fails unless its 1/cond lies within `band`
of rcond. Values are compared on pixels valid in both maps.
"""
function compare(x, y, subset)
    fx = isfinite.(x[:, :, subset])
    fy = isfinite.(y[:, :, subset])
    partial(f) = count(j -> any(f[:, :, j]) && !all(f[:, :, j]), axes(f, 3))
    differs = [j for j in axes(fx, 3) if fx[:, :, j] != fy[:, :, j]]
    unexplained = count(j -> abs(inverse_condition[subset[j]] - rcond) >= band, differs)
    both = [subset[j] for j in axes(fx, 3) if all(fx[:, :, j]) && all(fy[:, :, j])]
    result = Dict{String,Any}("pixels_compared" => length(both), "mask_mismatch" => length(differs),
                              "mask_mismatch_outside_band" => unexplained,
                              "partial_pixels" => partial(fx) + partial(fy))
    if isempty(both)
        result["pass"] = false
        return result
    end
    worst = 0.0
    for s in 1:nsky, q in 1:3
        reference = maximum(abs, y[s, q, both])
        worst = max(worst, maximum(abs.(x[s, q, both] .- y[s, q, both])) / reference)
    end
    result["max_abs_over_max"] = worst
    result["pass"] = result["partial_pixels"] == 0 && unexplained == 0 && worst <= limit
    return result
end

everything = collect(1:npix)
seen = [p for p in 1:npix if weight_map[p] > 0]
checks = Dict{String,Any}(
    "distinct_beams_route_a_vs_route_b" => compare(maps[:distinct][:a], maps[:distinct][:b], everything),
    "same_beam_route_a_vs_route_c" => compare(maps[:same][:a], route_c, everything),
    "same_beam_route_b_vs_route_c" => compare(maps[:same][:b], route_c, everything),
)
for (d, name) in enumerate(names)
    only_d = [p for p in seen if hit_map[p, d] > 0 && all(e -> e == d || hit_map[p, e] == 0, 1:ndet)]
    checks["single_$(name)_only_pixels_route_a_vs_smoke"] = compare(maps[:distinct][:a], smoke[d], only_d)
end
valid = count(p -> isfinite(maps[:distinct][:a][1, 1, p]), 1:npix)

h5open(paths.maps, "w") do f
    # Julia (pixel, IQU, sky) reads as (sky, IQU, pixel) from h5py.
    for key in keys(configs), route in (:a, :b)
        f["$(key)_route_$(route)"] = permutedims(maps[key][route], (3, 2, 1))
    end
    f["hits"] = hit_map
    f["weight_sum"] = weight_map
    f["h2"] = h2_map
    f["h4"] = h4_map
    f["inverse_condition"] = inverse_condition
    attrs = HDF5.attributes(f)
    attrs["case_id"] = cfg["case_id"]
    attrs["pixel_order"] = "HEALPix RING, 1-based in Julia (index 0 in h5py is pixel 1)"
    attrs["unseen"] = "NaN"
    attrs["detectors"] = join(names, ",")
    attrs["weights"] = weights
    attrs["distinct"] = "each detector with its own beam (the T2 reference)"
    attrs["same"] = "beam of the first detector on every detector (for route C)"
end

overlap = [p for p in seen if all(d -> hit_map[p, d] > 0, 1:ndet)]
checks["overlap_pixels_route_a_vs_route_c_same_beam"] = compare(maps[:same][:a], route_c, overlap)

# The comparator must reject single-element faults (Codex review of 5e23db8):
# a finite value written into one component of a rejected pixel, and a NaN
# written into one component of a valid pixel.
reference = maps[:distinct][:a]
rejected = findfirst(p -> weight_map[p] > 0 && !isfinite(reference[1, 1, p]), 1:npix)
accepted = findfirst(p -> isfinite(reference[1, 1, p]), 1:npix)
(rejected === nothing || accepted === nothing) && error("no rejected or no valid pixel for the comparator self-test")
fault = copy(reference); fault[nsky, 2, rejected] = 123.0
checks["comparator_fault_finite_in_rejected_pixel"] = compare(fault, reference, everything)
fault = copy(reference); fault[nsky, 3, accepted] = NaN
checks["comparator_fault_nan_in_valid_pixel"] = compare(fault, reference, everything)

# Expected outcome of every check in this mode; any deviation is a failure.
route_c_checks = ("same_beam_route_a_vs_route_c", "same_beam_route_b_vs_route_c",
                  "overlap_pixels_route_a_vs_route_c_same_beam")
expected = Dict(name => !startswith(name, "comparator_fault_") && !(HIT_AGNOSTIC && name in route_c_checks)
                for name in keys(checks))
for (name, check) in checks
    check["expected_pass"] = expected[name]
end
as_expected = all(checks[name]["pass"] == expected[name] for name in keys(checks))

summary = Dict{String,Any}(
    "mode" => mode,
    "case_id" => cfg["case_id"], "precision" => "Float64", "kappa" => c["kappa"],
    "beta_order" => c["beta_order"], "rcond" => rcond, "l_tile" => L_TILE, "device" => device,
    "tolerance_max_abs_over_max" => limit, "tolerance_mask_band" => band,
    "replication_route_c" => replication, "valid_pixels_distinct" => valid,
    "seconds_routes_a_b" => seconds_ab, "seconds_route_c" => seconds_c,
    "as_expected" => as_expected, "checks" => checks,
)
open(paths.summary, "w") do io
    TOML.print(io, summary)
end
TOML.print(stdout, summary)
if !as_expected
    unexpected = sort([name for (name, check) in checks if check["pass"] != expected[name]])
    println(stderr, "T2a: unexpected outcome in mode $mode: ", join(unexpected, ", "))
    exit(1)
end
