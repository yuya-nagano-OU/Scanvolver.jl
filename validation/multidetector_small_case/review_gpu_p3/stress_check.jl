# Claude review of Codex P3 (eca264a): check a synthetic checkpoint after a kill.
#
#   julia --project=ENV stress_check.jl PATH NPIX NDET NSKY BLOCK_PIXELS
#
# Opens read-only, reads the HWP mode records and the completion records, and compares
# every dataset of every committed block with the values stress_writer.jl writes.
# Prints one line: "CHECK ok committed=N" or "CHECK failed: <first problem>".
using HDF5

path = ARGS[1]
npix, ndet, nsky, bp = parse.(Int, ARGS[2:5])
nblocks = cld(npix, bp)
function check()
    h5open(path, "r") do file
        modes = read(file["detector_hwp_modes"])
        modes == fill("constant,cos4,sin4", ndet) || return "modes differ: $(first(modes, 2))"
        done = read(file["block_completed"])
        ver = read(file["block_hits_verified"]); sel = read(file["block_selected_hits"])
        all(in((0, 1)), done) || return "invalid completion codes"
        hits, psi2, psi4 = file["hits"], file["detector_psi2_sum"], file["detector_psi4_sum"]
        weight, h2, h4, rhs, map, ic = file["weight_sum"], file["h2"], file["h4"], file["weighted_rhs"], file["map"], file["inverse_condition"]
        for j in findall(==(1), done)
            pixels = ((j - 1) * bp + 1):min(j * bp, npix)
            n = length(pixels)
            ver[j] == 1 && sel[j] == n * ndet || return "block $j records differ"
            hits[pixels, :] == [Int64(j * 1000 + d) for _ in 1:n, d in 1:ndet] || return "block $j hits differ"
            psi2[pixels, :] == [ComplexF64(j, d) for _ in 1:n, d in 1:ndet] || return "block $j psi2 differ"
            psi4[pixels, :] == [ComplexF64(d, j) for _ in 1:n, d in 1:ndet] || return "block $j psi4 differ"
            weight[pixels] == fill(Float64(j), n) || return "block $j weight differs"
            h2[pixels] == fill(ComplexF64(j, 1), n) && h4[pixels] == fill(ComplexF64(j, 2), n) || return "block $j h2/h4 differ"
            rhs[pixels, :, :] == [ComplexF64(j, s + k) for _ in 1:n, k in 1:2, s in 1:nsky] || return "block $j rhs differs"
            map[pixels, :, :] == [Float64(j + s / 100 + k / 10) for _ in 1:n, k in 1:3, s in 1:nsky] || return "block $j map differs"
            ic[pixels] == fill(1 / j, n) || return "block $j inverse_condition differs"
        end
        "ok committed=$(count(==(1), done))"
    end
end
result = try
    check()
catch e
    "exception: " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
end
println(startswith(result, "ok") ? "CHECK " * result : "CHECK failed: " * result)
