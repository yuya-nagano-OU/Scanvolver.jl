# Claude review of Codex P3 (eca264a): cost of allocating the checkpoint at creation.
#
#   julia --project=ENV alloc_cost.jl DIR NPIX NDET NSKY
#
# Creates the chunked checkpoint datasets (layout of stress_writer2.jl) twice, with the
# default incremental allocation and with alloc_time = :early, and prints the creation
# time (create + flush + close), the file size, and what an unwritten pixel reads back
# as for hits (no fill value) and map (fill NaN). Deletes both files.
using HDF5

dir = ARGS[1]
npix, ndet, nsky = parse.(Int, ARGS[2:4])
c = min(1024, npix)
for (label, alloc) in (("incremental", (;)), ("early", (; alloc_time=:early)))
    path = joinpath(dir, "alloc_cost_$label.h5")
    t = @elapsed h5open(path, "w") do file
        for (name, T, dims, chunk, fill) in (("map", Float64, (npix, 3, nsky), (c, 3, min(nsky, 8)), NaN),
                                             ("hits", Int64, (npix, ndet), (c, 1), nothing),
                                             ("detector_psi2_sum", ComplexF64, (npix, ndet), (c, 1), nothing),
                                             ("detector_psi4_sum", ComplexF64, (npix, ndet), (c, 1), nothing),
                                             ("weighted_rhs", ComplexF64, (npix, 2, nsky), (c, 2, min(nsky, 8)), nothing),
                                             ("weight_sum", Float64, (npix,), (c,), nothing),
                                             ("h2", ComplexF64, (npix,), (c,), nothing),
                                             ("h4", ComplexF64, (npix,), (c,), nothing),
                                             ("inverse_condition", Float64, (npix,), (c,), nothing))
            d = fill === nothing ? create_dataset(file, name, T, dims; chunk, alloc...) :
                                   create_dataset(file, name, T, dims; chunk, fill_value=fill, alloc...)
            close(d)
        end
        HDF5.flush(file)
    end
    size_gb = filesize(path) / 1e9
    hits1, map1 = h5open(path, "r") do f; (f["hits"][npix, ndet], f["map"][npix, 1, 1]); end
    println(label, ": create ", round(t; digits=1), " s, file ", round(size_gb; digits=2), " GB, unwritten hits=", hits1, " map=", map1)
    rm(path)
end
