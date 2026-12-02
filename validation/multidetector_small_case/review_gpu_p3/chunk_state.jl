# Claude review of Codex P3 (eca264a): where the chunks of a synthetic checkpoint live.
#
#   julia --project=ENV chunk_state.jl PATH
#
# Prints, for every chunked dataset of stress_writer2.jl, the number of allocated chunks,
# a hash of their file addresses and the end of the last chunk, then the file size.
# Two outputs are identical when no chunk was allocated or moved in between. Uses the
# H5Dchunk_iter path of HDF5.jl (_get_chunk_info_all_by_iter): get_chunk_info_all falls
# back to one H5Dget_chunk_info per chunk with libhdf5 2.x, which is O(N^2) here.
using HDF5

path = ARGS[1]
h5open(path, "r") do file
    for name in ("map", "hits", "detector_psi2_sum", "detector_psi4_sum", "weighted_rhs",
                 "weight_sum", "h2", "h4", "inverse_condition")
        line = try
            info = HDF5._get_chunk_info_all_by_iter(file[name])
            addr = sort!(UInt64[c.addr for c in info])
            "chunks=$(length(info)) addr_hash=$(string(hash(addr); base=16)) end=$(isempty(info) ? 0 : maximum(c.addr + c.size for c in info))"
        catch e
            "error: " * first(replace(sprint(showerror, e), '\n' => ' '), 160)
        end
        println(rpad(name, 20), line)
    end
end
println("filesize ", filesize(path))
