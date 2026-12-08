# Claude (2026-12-08): GPU ringD probe for the review of b7c7091 (ringD recurrence in Float64, stored as Float32).
#
#     julia --project=SRC ringd_probe.jl LABEL OUTDIR
#
# Run unchanged for the old (78a5fd7) and new (b7c7091) source. nside 512, lmax 1024,
# Mmax = κ + bnmax = 16 + 44 = 60 (Codex's probe used 50). 24 angles: θ = 0, π and 22 HEALPix
# ring colatitudes from Scanvolver's own ring_geometry (both polar caps, cap/belt edges, equator).
# Per angle, both precisions are filled on the GPU, then:
#   - CRC32c of the whole Float64 and Float32 buffers (old vs new compared afterwards);
#   - imaginary parts all zero;
#   - over the whole buffer: max |d32 - d64| and where, the number of entries whose Float32 bits
#     differ from Float32.(d64), and how many nonzero d64 lie below floatmin(Float32);
#   - values at fixed (l, m, M) samples, for the explicit-sum reference (explicit_reference.jl);
#   - fill + kernel time with CUDA events, median of 3.
using Scanvolver, CUDA, HDF5, CRC32c, TOML, Statistics
const SV = Scanvolver

label, outdir = ARGS
mkpath(outdir)
cp = ConvolutionParams(nside_output=512, lstart=0, lstop=1024, lmax=1024, numofsky=1, numofbeam=1,
                       bnmax=44, κ=16)
const L = cp.lstop
const MMAX = calc_Mmax(cp, L)
const ROWS, COLS = 2L + 1, 2MMAX + 1
rings = [1, 2, 3, 4, 8, 32, 128, 256, 511, 512, 513, 1024, 1535, 1536, 1537, 1792, 2016, 2040, 2044, 2045,
         2046, 2047]
angles = [0.0; [SV.ring_geometry(cp, r).theta for r in rings]; Float64(pi)]
names = ["theta_0"; ["ring_$r" for r in rings]; "theta_pi"]

samples = NTuple{3,Int}[]
for l in (1, 2, 10, 63, 64, 255, 256, 511, 512, 777, 1000, 1023, 1024),
    M in (0, 1, 2, 3, 5, 10, 20, 30, 45, 59, 60, -1, -5, -30, -60)
    abs(M) <= min(MMAX, l) || continue
    for m in unique(vcat(M .+ (-4:4), [-M, 0, -l, l, l ÷ 2, -(l ÷ 2), l - 1, -(l - 1)]))
        abs(m) <= l && push!(samples, (l, m, M))
    end
end
linear(l, m, M) = (m + l + 1) + (M + min(MMAX, l)) * ROWS + l * ROWS * COLS
ids = CuArray([linear(s...) for s in samples])

crc(a) = (h = Array(a); GC.@preserve h crc32c(unsafe_wrap(Array, Ptr{UInt8}(pointer(h)), sizeof(h))))
lmM(ci) = (l = ci[3] - 1; (l=l, m=ci[1] - l - 1, M=ci[2] - min(MMAX, l) - 1))

c64 = ringd_context(cp; precision=Float64)
c32 = ringd_context(cp; precision=Float32)
v64 = zeros(Float64, length(angles), length(samples))
v32 = zeros(Float32, length(angles), length(samples))
records = Dict{String,Any}[]
try
    @assert size(c64.ringd) == (ROWS, COLS, L + 1) && size(c32.ringd) == (ROWS, COLS, L + 1)
    for (i, θ) in enumerate(angles)
        t64 = median([CUDA.@elapsed ringd_blocks_recursion_gpu!(c64, cp, θ) for _ in 1:3])
        t32 = median([CUDA.@elapsed ringd_blocks_recursion_gpu!(c32, cp, θ) for _ in 1:3])
        b64 = CUDA.@sync ringd_blocks_recursion_gpu!(c64, cp, θ)
        b32 = CUDA.@sync ringd_blocks_recursion_gpu!(c32, cp, θ)
        r64, r32 = real.(b64), real.(b32)
        imag_zero = !any(!iszero, imag.(b64)) && !any(!iszero, imag.(b32))
        err, at = findmax(abs.(Float64.(r32) .- r64))
        rounded = Float32.(r64)
        bit_mismatches = count(reinterpret(UInt32, r32) .!= reinterpret(UInt32, rounded))
        below_floatmin = count((r64 .!= 0) .& (abs.(r64) .< floatmin(Float32)))
        zeroed_in_32 = count((r64 .!= 0) .& (r32 .== 0))
        v64[i, :] = Array(vec(r64)[ids])
        v32[i, :] = Array(vec(r32)[ids])
        where_ = lmM(at)
        push!(records, Dict("name" => names[i], "theta" => θ, "crc64" => Int(crc(b64)), "crc32" => Int(crc(b32)),
            "imag_zero" => imag_zero, "max_abs_32_minus_64" => err, "max_at_l" => where_.l,
            "max_at_m" => where_.m, "max_at_M" => where_.M, "d64_at_max" => CUDA.@allowscalar(r64[at]),
            "bit_mismatches_vs_rounded_64" => bit_mismatches, "nonzero_below_floatmin32" => below_floatmin,
            "nonzero_64_zero_in_32" => zeroed_in_32, "seconds_64" => t64, "seconds_32" => t32))
        CUDA.unsafe_free!(r64); CUDA.unsafe_free!(r32); CUDA.unsafe_free!(rounded)
        println(rpad(names[i], 10), " θ=", θ, " max|d32-d64|=", err, " at ", where_, " bitdiff=", bit_mismatches,
                " t64=", round(1e3t64; digits=2), " ms t32=", round(1e3t32; digits=2), " ms")
        flush(stdout)
    end
finally
    free_ringd_context!(c64); free_ringd_context!(c32); CUDA.unsafe_free!(ids)
end

h5open(joinpath(outdir, "samples_$label.h5"), "w") do f
    f["angles"] = angles
    f["names"] = names
    f["samples_lmM"] = permutedims(reduce(hcat, [collect(s) for s in samples]))
    f["values64"] = v64
    f["values32"] = v32
end
open(joinpath(outdir, "probe_$label.toml"), "w") do io
    TOML.print(io, Dict("label" => label, "source" => pkgdir(Scanvolver), "lmax" => L, "Mmax" => MMAX,
        "device" => CUDA.name(CUDA.device()), "cuda_jl" => string(pkgversion(CUDA)), "records" => records);
        sorted=true)
end
println("DONE $label")
