# Claude review of Codex P3 (eca264a): synthetic checkpoint writer at production size.
#
#   julia --project=ENV stress_writer.jl PATH VARIANT NPIX NDET NSKY BLOCK_PIXELS
#
# CPU and HDF5 only. Dataset names, shapes, chunking, fill values and the commit order
# mirror PointingCheckpoints.open_checkpoint / commit_block! and the per-detector writes
# of on_the_fly.jl. Every block gets deterministic values (see expected_* in
# stress_check.jl). VARIANT "rewrite" also rewrites the vlen detector_hwp_modes entry
# of each detector in every block (a85e866); "once" writes them only at creation
# (eca264a). Creates PATH or continues the first uncommitted block (resume). Prints
# "COMMIT <block>" after each commit and "ALL DONE" at the end.
using HDF5

path, variant = ARGS[1:2]
npix, ndet, nsky, bp = parse.(Int, ARGS[3:6])
variant in ("rewrite", "once") || error("unknown variant")
nblocks = cld(npix, bp)
modes = fill("constant,cos4,sin4", ndet)
c = min(1024, npix)
present = ispath(path)
file = h5open(path, present ? "r+" : "w")
if !present
    attributes(file)["schema"] = "Claude review synthetic checkpoint (layout of PointingCheckpoints)"
    file["run_state"] = UInt8[0]
    file["block_completed"] = zeros(UInt8, nblocks)
    file["block_selected_hits"] = zeros(Int64, nblocks)
    file["block_valid_pixels"] = zeros(Int64, nblocks)
    file["block_hits_verified"] = zeros(UInt8, nblocks)
    for (name, T, dims, chunk, fill) in (("map", Float64, (npix, 3, nsky), (c, 3, min(nsky, 8)), NaN),
                                         ("hits", Int64, (npix, ndet), (c, 1), nothing),
                                         ("detector_psi2_sum", ComplexF64, (npix, ndet), (c, 1), nothing),
                                         ("detector_psi4_sum", ComplexF64, (npix, ndet), (c, 1), nothing),
                                         ("weighted_rhs", ComplexF64, (npix, 2, nsky), (c, 2, min(nsky, 8)), nothing),
                                         ("weight_sum", Float64, (npix,), (c,), nothing),
                                         ("h2", ComplexF64, (npix,), (c,), nothing),
                                         ("h4", ComplexF64, (npix,), (c,), nothing),
                                         ("inverse_condition", Float64, (npix,), (c,), nothing))
        d = fill === nothing ? create_dataset(file, name, T, dims; chunk) : create_dataset(file, name, T, dims; chunk, fill_value=fill)
        close(d)
    end
    file["detector_hwp_modes"] = modes
    HDF5.flush(file)
end
ds = (map=file["map"], hits=file["hits"], psi2=file["detector_psi2_sum"], psi4=file["detector_psi4_sum"],
      rhs=file["weighted_rhs"], weight=file["weight_sum"], h2=file["h2"], h4=file["h4"], ic=file["inverse_condition"])
done_ds, sel, val, ver, state = file["block_completed"], file["block_selected_hits"], file["block_valid_pixels"],
                                file["block_hits_verified"], file["run_state"]
state[1] = UInt8(0)
done = read(done_ds)
for j in 1:nblocks
    done[j] == 1 && continue
    pixels = ((j - 1) * bp + 1):min(j * bp, npix)
    n = length(pixels)
    for d in 1:ndet
        if variant == "rewrite"
            m = file["detector_hwp_modes"]
            try; m[d:d] = [modes[d]]; finally; close(m); end
        end
        ds.hits[pixels, d] = fill(Int64(j * 1000 + d), n)
        ds.psi2[pixels, d] = fill(ComplexF64(j, d), n)
        ds.psi4[pixels, d] = fill(ComplexF64(d, j), n)
    end
    ds.weight[pixels] = fill(Float64(j), n)
    ds.h2[pixels] = fill(ComplexF64(j, 1), n)
    ds.h4[pixels] = fill(ComplexF64(j, 2), n)
    ds.rhs[pixels, :, :] = [ComplexF64(j, s + k) for _ in 1:n, k in 1:2, s in 1:nsky]
    ds.map[pixels, :, :] = [Float64(j + s / 100 + k / 10) for _ in 1:n, k in 1:3, s in 1:nsky]
    ds.ic[pixels] = fill(1 / j, n)
    # commit_block!: verified, hits and valid, flush, then the completion marker, flush
    ver[j] = UInt8(1); sel[j] = Int64(n * ndet); val[j] = Int64(n)
    HDF5.flush(file)
    done_ds[j] = UInt8(1)
    HDF5.flush(file)
    println("COMMIT ", j); flush(stdout)
end
state[1] = UInt8(1)
HDF5.flush(file)
close(file)
println("ALL DONE"); flush(stdout)
