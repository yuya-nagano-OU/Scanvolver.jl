# Claude review of Codex P3 (eca264a): check a synthetic checkpoint after a kill (v2).
#
#   julia --project=ENV stress_check2.jl PATH NPIX NDET NSKY BLOCK_PIXELS
#
# Reads every dataset in full, as read_pointing_hdf5 does, then compares every
# committed block with the values stress_writer2.jl writes. One line:
# "CHECK ok committed=N" or "CHECK failed: <first problem>".
using HDF5

path = ARGS[1]
npix, ndet, nsky, bp = parse.(Int, ARGS[2:5])
expected = Dict(
    "hits" => (j, n) -> [Int64(j * 1000 + d) for _ in 1:n, d in 1:ndet],
    "detector_psi2_sum" => (j, n) -> [ComplexF64(j, d) for _ in 1:n, d in 1:ndet],
    "detector_psi4_sum" => (j, n) -> [ComplexF64(d, j) for _ in 1:n, d in 1:ndet],
    "weight_sum" => (j, n) -> fill(Float64(j), n),
    "h2" => (j, n) -> fill(ComplexF64(j, 1), n),
    "h4" => (j, n) -> fill(ComplexF64(j, 2), n),
    "weighted_rhs" => (j, n) -> [ComplexF64(j, s + k) for _ in 1:n, k in 1:2, s in 1:nsky],
    "map" => (j, n) -> [Float64(j + s / 100 + k / 10) for _ in 1:n, k in 1:3, s in 1:nsky],
    "inverse_condition" => (j, n) -> fill(1 / j, n))
function check()
    h5open(path, "r") do file
        read(file["detector_hwp_modes"]) == fill("constant,cos4,sin4", ndet) || return "modes differ"
        done = read(file["block_completed"])
        ver = read(file["block_hits_verified"]); sel = read(file["block_selected_hits"])
        all(in((0, 1)), done) || return "invalid completion codes"
        committed = findall(==(1), done)
        for j in committed
            n = length(((j - 1) * bp + 1):min(j * bp, npix))
            ver[j] == 1 && sel[j] == n * ndet || return "block $j records differ"
        end
        for (name, f) in expected
            x = try
                read(file[name])
            catch e
                return "full read of $name: " * first(replace(sprint(showerror, e), '\n' => ' '), 200)
            end
            for j in committed
                pixels = ((j - 1) * bp + 1):min(j * bp, npix)
                selectdim(x, 1, pixels) == f(j, length(pixels)) || return "block $j $name differs"
            end
        end
        "ok committed=$(length(committed))"
    end
end
result = try
    check()
catch e
    "exception: " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
end
println(startswith(result, "ok") ? "CHECK " * result : "CHECK failed: " * result)
