# Claude (2026-12-08): independent reference for the ringD probe of the b7c7091 review.
#
#     julia -t 16 --project=SRC explicit_reference.jl OUTDIR
#
# Reads OUTDIR/probe_{old,new}.toml and samples_{old,new}.h5 from ringd_probe.jl.
# Reference: Wigner's explicit sum for d^l_{m'm}(β) in BigFloat (3328 bits; the largest cancellation,
# about 2^(2l) = 2^2048 at l = 1024, leaves > 1000 bits), at the exact Float64 angles the GPU received.
# It shares nothing with the l-recurrence, the seeds or the scaling in Scanvolver.
# The storage convention (d_{mM} or d_{Mm}, which differ by (-1)^{m-M}) is taken from whichever
# matches the new Float64 values; both residuals are reported.
# Writes OUTDIR/reference_summary.toml and prints the comparison.
using HDF5, TOML, Printf

outdir = ARGS[1]
setprecision(BigFloat, 3328)
const FACT = [BigFloat(factorial(big(n))) for n in 0:2050]
fact(n) = FACT[n + 1]

# d^l_{mp,m}(β), standard (Wigner / Edmonds) form; cpow[k+1] = cos(β/2)^k, spow[k+1] = sin(β/2)^k.
function wigner_d(l, mp, m, cpow, spow)
    acc = zero(BigFloat)
    for k in max(0, m - mp):min(l + m, l - mp)
        t = cpow[2l + m - mp - 2k + 1] * spow[mp - m + 2k + 1] /
            (fact(l + m - k) * fact(k) * fact(mp - m + k) * fact(l - mp - k))
        isodd(mp - m + k) ? (acc -= t) : (acc += t)
    end
    return sqrt(fact(l + mp) * fact(l - mp) * fact(l + m) * fact(l - m)) * acc
end

load(label) = h5open(joinpath(outdir, "samples_$label.h5")) do f
    (angles=read(f["angles"]), names=read(f["names"]), lmM=read(f["samples_lmM"]),
     v64=read(f["values64"]), v32=read(f["values32"]))
end
old, new = load("old"), load("new")
@assert old.angles == new.angles && old.lmM == new.lmM
nang, ns = size(new.v64)

# ref_mM[i, j] = d^l_{m M}(θ_i); the other convention is (-1)^{m-M} times it.
ref = Matrix{Float64}(undef, nang, ns)
t0 = time()
for i in 1:nang
    β = BigFloat(new.angles[i])
    c, s = cos(β / 2), sin(β / 2)
    cpow = Vector{BigFloat}(undef, 2051); spow = Vector{BigFloat}(undef, 2051)
    cpow[1] = one(BigFloat); spow[1] = one(BigFloat)
    for k in 2:2051
        cpow[k] = cpow[k - 1] * c; spow[k] = spow[k - 1] * s
    end
    Threads.@threads for j in 1:ns
        l, m, M = new.lmM[j, 1], new.lmM[j, 2], new.lmM[j, 3]
        ref[i, j] = Float64(wigner_d(l, m, M, cpow, spow))
    end
    @printf("%-10s reference done (%.0f s)\n", new.names[i], time() - t0); flush(stdout)
end
sgn = [isodd(new.lmM[j, 2] - new.lmM[j, 3]) ? -1.0 : 1.0 for j in 1:ns]
ref_other = ref .* sgn'

res_mM = maximum(abs.(new.v64 .- ref)); res_Mm = maximum(abs.(new.v64 .- ref_other))
convention = res_mM <= res_Mm ? "d^l_{m M} (row m, column M)" : "d^l_{M m}"
R = res_mM <= res_Mm ? ref : ref_other
println("convention: ", convention, "  new64 residual d_mM ", res_mM, "  d_Mm ", res_Mm)

function worst(v)
    d = abs.(Float64.(v) .- R)
    e, k = findmax(d)
    i, j = Tuple(CartesianIndices(d)[k])
    (err=e, name=new.names[i], l=new.lmM[j, 1], m=new.lmM[j, 2], M=new.lmM[j, 3], ref=R[i, j],
     per_angle=vec(maximum(d; dims=2)))
end
rows = Dict(k => worst(v) for (k, v) in ("old64" => old.v64, "new64" => new.v64, "old32" => old.v32,
                                         "new32" => new.v32))
for k in ("old64", "new64", "old32", "new32")
    w = rows[k]
    @printf("%-6s max |value - reference| = %.3e at %s l=%d m=%d M=%d (reference %.3e)\n", k, w.err, w.name,
            w.l, w.m, w.M, w.ref)
end
println("\nper angle max |value - reference| (samples)")
@printf("%-10s %22s %10s %10s %10s %10s\n", "angle", "theta", "old64", "new64", "old32", "new32")
for i in 1:nang
    @printf("%-10s %22.17g %10.2e %10.2e %10.2e %10.2e\n", new.names[i], new.angles[i],
            rows["old64"].per_angle[i], rows["new64"].per_angle[i], rows["old32"].per_angle[i],
            rows["new32"].per_angle[i])
end

samples_old64_equal_new64 = isequal(old.v64, new.v64)
samples_new32_is_rounded_new64 = isequal(new.v32, Float32.(new.v64))
println("\nsamples: old64 == new64 bitwise: ", samples_old64_equal_new64,
        "; new32 == Float32.(new64) bitwise: ", samples_new32_is_rounded_new64)

po = TOML.parsefile(joinpath(outdir, "probe_old.toml")); pn = TOML.parsefile(joinpath(outdir, "probe_new.toml"))
crc64_equal = [a["crc64"] == b["crc64"] for (a, b) in zip(po["records"], pn["records"])]
println("\nwhole buffers (", length(crc64_equal), " angles)")
println("  Float64 CRC32c old == new at every angle: ", all(crc64_equal))
println("  new: Float32 bits == Float32.(Float64) everywhere: ",
        all(r["bit_mismatches_vs_rounded_64"] == 0 for r in pn["records"]))
println("  imag all zero (old, new): ", all(r["imag_zero"] for r in po["records"]), ", ",
        all(r["imag_zero"] for r in pn["records"]))
@printf("%-10s %10s %22s %10s %22s %9s %9s\n", "angle", "old max", "at (l,m,M)", "new max", "at (l,m,M)",
        "old t32", "new t32")
for (a, b) in zip(po["records"], pn["records"])
    @printf("%-10s %10.2e %22s %10.2e %22s %8.2fms %8.2fms\n", a["name"], a["max_abs_32_minus_64"],
            "($(a["max_at_l"]),$(a["max_at_m"]),$(a["max_at_M"]))", b["max_abs_32_minus_64"],
            "($(b["max_at_l"]),$(b["max_at_m"]),$(b["max_at_M"]))", 1e3a["seconds_32"], 1e3b["seconds_32"])
end
time_sum(p, k) = sum(r[k] for r in p["records"])
@printf("kernel+fill time, sum over angles: old t64 %.3f s, t32 %.3f s; new t64 %.3f s, t32 %.3f s\n",
        time_sum(po, "seconds_64"), time_sum(po, "seconds_32"), time_sum(pn, "seconds_64"),
        time_sum(pn, "seconds_32"))

open(joinpath(outdir, "reference_summary.toml"), "w") do io
    TOML.print(io, Dict(
        "convention" => convention, "new64_residual_d_mM" => res_mM, "new64_residual_d_Mm" => res_Mm,
        "samples" => ns, "angles" => nang, "bigfloat_bits" => precision(BigFloat),
        "max_abs_vs_reference" => Dict(k => Dict("err" => w.err, "angle" => w.name, "l" => w.l, "m" => w.m,
            "M" => w.M, "reference" => w.ref, "per_angle" => w.per_angle) for (k, w) in rows),
        "samples_old64_equal_new64" => samples_old64_equal_new64,
        "samples_new32_is_rounded_new64" => samples_new32_is_rounded_new64,
        "whole_buffer_crc64_equal_all" => all(crc64_equal),
        "whole_buffer_new_bit_mismatches_total" => sum(r["bit_mismatches_vs_rounded_64"] for r in pn["records"]),
        "whole_buffer_old_max_abs_32_minus_64" => maximum(r["max_abs_32_minus_64"] for r in po["records"]),
        "whole_buffer_new_max_abs_32_minus_64" => maximum(r["max_abs_32_minus_64"] for r in pn["records"]));
        sorted=true)
end
println("DONE reference")
