# Exploration only: how pixel conditioning depends on duration and detector orientation.
using Falcons, Healpix, LinearAlgebra, Printf

scan, inst = satellite_preset(:LiteBIRD)
nside = 32
res = Resolution(nside)
npix = nside2npix(nside)
rcond = 1e-2

function sums(fθ, fφ, orient_deg, days, rate, w)
    q = detector_quat(deg2rad(fθ), deg2rad(fφ); ψ = deg2rad(orient_deg))
    det = DetectorInfo(name = "x", sampling_rate_hz = rate, quat = q)
    obs = Observation(scan, inst, det; start_time_s = 0.0, duration_s = days * 86400.0)
    p, _ = get_pointings(obs; detector_idx = 1)
    n = zeros(npix); h2 = zeros(ComplexF64, npix); h4 = zeros(ComplexF64, npix)
    for k in axes(p, 2)
        pix = ang2pixRing(res, p[1, k], p[2, k])
        n[pix] += w; h2[pix] += w * cis(2p[3, k]); h4[pix] += w * cis(4p[3, k])
    end
    return n, h2, h4
end

function invcond(n, h2, h4)
    out = fill(NaN, npix)
    for p in 1:npix
        n[p] > 0 || continue
        a = h2[p] / n[p]; b = h4[p] / n[p]
        m = ComplexF64[1 0.5conj(a) 0.5a; 0.5a 0.25 0.25b; 0.5conj(a) 0.25conj(b) 0.25]
        out[p] = 1 / cond(m)
    end
    return out
end

function report(label, ic)
    seen = .!isnan.(ic)
    v = ic[seen]
    @printf("%-28s seen=%5d valid=%5d (%.2f)  near=%5d  median=%.4f\n", label, count(seen),
            count(>(rcond), v), count(>(rcond), v) / max(1, count(seen)),
            count(x -> rcond / 2 < x < 2rcond, v), median(sort(v)))
end
median(v) = v[cld(length(v), 2)]

for days in (7, 30, 60, 90), orientB in (45.0, 60.0)
    rate = 1.0
    A = sums(4.0, 0.0, 0.0, days, rate, 1.0)
    B = sums(8.0, 135.0, orientB, days, rate, 2.5)
    icA = invcond(A...)
    icB = invcond(B...)
    icC = invcond(A[1] .+ B[1], A[2] .+ B[2], A[3] .+ B[3])
    println("days=$days orientB=$orientB")
    report("  A", icA); report("  B", icB); report("  combined", icC)
    onlyA = count((A[1] .> 0) .& (B[1] .== 0)); onlyB = count((A[1] .== 0) .& (B[1] .> 0))
    validOnlyA = count(p -> A[1][p] > 0 && B[1][p] == 0 && icA[p] > rcond, 1:npix)
    validOnlyB = count(p -> A[1][p] == 0 && B[1][p] > 0 && icB[p] > rcond, 1:npix)
    println("  onlyA=$onlyA (valid $validOnlyA)  onlyB=$onlyB (valid $validOnlyB)")
end
