# Disk-space preflight for the on-the-fly pointing checkpoints.
#
# The dataset table below is the schema used by the checkpoint writer in the
# Falcons extension, so the estimate and the files cannot silently diverge.
# Every size uses checked Int arithmetic: an overflow raises OverflowError.

const _DISK_NOTE = "Early diagnostic only: free space is not reserved. Other processes, quotas, " *
    "filesystem compression/reservation or later I/O failures can still change or exhaust it."

_checked_prod(values) = foldl(Base.Checked.checked_mul, values; init=1)
_checked_sum(values) = foldl(Base.Checked.checked_add, values; init=0)

function _positive_count(value, label)
    value isa Integer && !(value isa Bool) && 0 < value <= typemax(Int) ||
        throw(ArgumentError("$label must be a positive integer"))
    Int(value)
end
function _nonnegative_count(value, label)
    value isa Integer && !(value isa Bool) && 0 <= value <= typemax(Int) ||
        throw(ArgumentError("$label must be a nonnegative integer"))
    Int(value)
end

"""
    pointing_checkpoint_datasets(npix, ndet, nsky, nblocks; verify_hits=true)

Datasets of `Scanvolver.pointing_combined_hdf5.v1` with element type, Julia
dimensions and HDF5 chunk shape (`nothing` for contiguous storage). The
checkpoint writer creates its chunked datasets from this table.
"""
function pointing_checkpoint_datasets(npix, ndet, nsky, nblocks; verify_hits::Bool=true)
    np = _positive_count(npix, "npix"); nd = _positive_count(ndet, "ndet")
    ns = _positive_count(nsky, "nsky"); nb = _positive_count(nblocks, "nblocks")
    pc = min(1024, np); sc = min(ns, 8)
    spec(name, T, dims, chunk=nothing) = (; name, eltype=T, dims, chunk)
    table = Any[
        spec("map", Float64, (np, 3, ns), (pc, 3, sc)),
        spec("hits", Int64, (np, nd), (pc, 1)),
        spec("detector_psi2_sum", ComplexF64, (np, nd), (pc, 1)),
        spec("detector_psi4_sum", ComplexF64, (np, nd), (pc, 1)),
        spec("weighted_rhs", ComplexF64, (np, 2, ns), (pc, 2, sc)),
        spec("weight_sum", Float64, (np,), (pc,)),
        spec("h2", ComplexF64, (np,), (pc,)),
        spec("h4", ComplexF64, (np,), (pc,)),
        spec("inverse_condition", Float64, (np,), (pc,)),
        spec("pixel_blocks", Int64, (nb, 4)),
        spec("run_state", UInt8, (1,)),
        spec("block_completed", UInt8, (nb,)),
        spec("block_selected_hits", Int64, (nb,)),
        spec("block_valid_pixels", Int64, (nb,)),
    ]
    if verify_hits
        push!(table, spec("prepass_expected_hits", Int64, (nb, nd), (min(1024, nb), 1)),
              spec("prepass_completed", UInt8, (nd,)), spec("block_hits_verified", UInt8, (nb,)))
    end
    table
end

"Allocated raw bytes and chunk count; early allocation stores every edge chunk whole."
function _dataset_allocation(d)
    if d.chunk === nothing
        return (; bytes=Base.Checked.checked_mul(_checked_prod(d.dims), sizeof(d.eltype)), chunks=0)
    end
    chunks = _checked_prod(cld.(d.dims, d.chunk))
    (; bytes=Base.Checked.checked_mul(chunks, Base.Checked.checked_mul(_checked_prod(d.chunk), sizeof(d.eltype))), chunks)
end

"""
    pointing_checkpoint_bytes(npix, ndet, nsky, nblocks; verify_hits=true, config_bytes=0)

Estimated on-disk bytes of one combined-map checkpoint (`maps.h5`). `data_bytes`
is exact for the early-allocated schema: unfiltered chunks are counted whole,
including partial edge chunks. `metadata_bytes` is a conservative allowance for
HDF5 metadata, attributes and filesystem rounding:

    1 MiB + 128*chunks + 256*ndet + 192*nblocks + 2*config_bytes

where `config_bytes` is the length of the TOML configuration, which is stored
inside the provenance attribute and copied by merges. 128 bytes per chunk
exceeds a half-full version-1 chunk B-tree of rank-3 datasets (about 100 bytes).
"""
function pointing_checkpoint_bytes(npix, ndet, nsky, nblocks; verify_hits::Bool=true, config_bytes=0)
    text = _nonnegative_count(config_bytes, "config_bytes")
    datasets = [(; d.name, _dataset_allocation(d)...) for d in pointing_checkpoint_datasets(npix, ndet, nsky, nblocks; verify_hits)]
    data = _checked_sum(d.bytes for d in datasets); chunks = _checked_sum(d.chunks for d in datasets)
    mul = Base.Checked.checked_mul
    metadata = _checked_sum((1 << 20, mul(128, chunks), mul(256, Int(ndet)), mul(192, Int(nblocks)), mul(2, text)))
    (; data_bytes=data, metadata_bytes=metadata, total_bytes=Base.Checked.checked_add(data, metadata), chunks, datasets)
end

"""
    pointing_coverage_bytes(nsamples, coverage_block, nblocks)

Estimated bytes of one detector's prepass coverage file: Int32 minimum and
maximum pixels per time block, Int32 block ends and Int64 hit counts per pixel
block (contiguous), plus a 64 KiB HDF5/filesystem allowance.
"""
function pointing_coverage_bytes(nsamples, coverage_block, nblocks)
    n = _positive_count(nsamples, "nsamples"); b = _positive_count(coverage_block, "coverage_block")
    nb = _positive_count(nblocks, "nblocks"); mul = Base.Checked.checked_mul
    data = Base.Checked.checked_add(mul(8, cld(n, b)), mul(12, nb))
    (; data_bytes=data, metadata_bytes=64 << 10, total_bytes=Base.Checked.checked_add(data, 64 << 10))
end

"Name of one detector's prepass coverage file in a run directory."
pointing_coverage_path(output_dir, detector::Integer) = joinpath(output_dir, "coverage_$(detector).h5")

"""
    pointing_disk_requirement(output_dir; npix, ndet, nsky, nblocks, nsamples=Int[],
                              coverage_block=128, verify_hits=true, config_bytes=0,
                              coverage=true, exists=ispath)

Files one run (`coverage=true`) or merge (`coverage=false`) directory may create.
An existing checkpoint or coverage file needs no new bytes: resume reuses the
fully pre-allocated file after read-only validation. The `auxiliary` entry
(config, summary, worker options and logs: `1 MiB + 2*config_bytes +
256*nblocks`) is always counted because summaries and logs are rewritten.
"""
function pointing_disk_requirement(output_dir::AbstractString; npix, ndet, nsky, nblocks, nsamples=Int[],
        coverage_block=128, verify_hits::Bool=true, config_bytes=0, coverage::Bool=true, exists=ispath)
    dir = String(output_dir)
    entry(path, role, bytes) = (present = exists(path) === true;
        (; path, role, bytes, exists=present, required_bytes=present ? 0 : bytes))
    checkpoint = pointing_checkpoint_bytes(npix, ndet, nsky, nblocks; verify_hits, config_bytes)
    files = [entry(joinpath(dir, "maps.h5"), "checkpoint", checkpoint.total_bytes)]
    if coverage
        length(nsamples) == ndet || throw(ArgumentError("one sample count per detector is required"))
        for (d, n) in enumerate(nsamples)
            push!(files, entry(pointing_coverage_path(dir, d), "coverage", pointing_coverage_bytes(n, coverage_block, nblocks).total_bytes))
        end
    end
    mul = Base.Checked.checked_mul
    aux = _checked_sum((1 << 20, mul(2, _nonnegative_count(config_bytes, "config_bytes")), mul(256, Int(nblocks))))
    push!(files, (; path=joinpath(dir, "summary.toml"), role="auxiliary", bytes=aux, exists=false, required_bytes=aux))
    files
end

"Nearest existing path at or above `path`; free space is observed there."
function existing_ancestor(path::AbstractString)
    current = abspath(path)
    while !ispath(current)
        parent = dirname(current)
        parent == current && throw(ArgumentError("no existing ancestor of $path"))
        current = parent
    end
    current
end

"Filesystem identity and bytes available to this user at an existing path."
function default_disk_probe(path::AbstractString)
    (; filesystem=string(stat(path).device), available_bytes=Int(Base.diskstat(path).available))
end

"""
    disk_space_report(files; probe=Scanvolver.default_disk_probe, context="output")

Compare the new bytes of `files` (entries from `pointing_disk_requirement`) with
free space. Each file's directory is resolved to its nearest existing ancestor,
which `probe(path)` maps to `(; filesystem, available_bytes)`. Requirements are
summed per filesystem identity, never across different filesystems. A
filesystem is sufficient when `required_bytes <= available_bytes`. Nothing is
created. The result is a NamedTuple; see `InsufficientDiskSpaceError`.
"""
function disk_space_report(files; probe=default_disk_probe, context::AbstractString="output")
    anchors = Dict{String,String}(); observed = Dict{String,Any}()
    order = String[]; groups = Dict{String,Any}()
    for file in files
        bytes = _nonnegative_count(file.required_bytes, "required_bytes")
        dir = dirname(abspath(file.path))
        anchor = get!(() -> existing_ancestor(dir), anchors, dir)
        seen = get!(observed, anchor) do
            value = probe(anchor)
            available = value.available_bytes
            available isa Integer && !(available isa Bool) && 0 <= available <= typemax(Int) ||
                throw(ArgumentError("disk probe returned invalid available bytes for $anchor"))
            (; filesystem=string(value.filesystem), available_bytes=Int(available))
        end
        key = seen.filesystem
        if !haskey(groups, key)
            push!(order, key)
            groups[key] = (; anchor, available_bytes=seen.available_bytes, required_bytes=0, files=0, new_files=0)
        end
        g = groups[key]
        groups[key] = (; g.anchor, available_bytes=min(g.available_bytes, seen.available_bytes),
            required_bytes=Base.Checked.checked_add(g.required_bytes, bytes), files=g.files + 1,
            new_files=g.new_files + (bytes > 0 && file.role != "auxiliary"))
    end
    filesystems = [begin
        g = groups[key]
        (; filesystem=key, g.anchor, g.required_bytes, g.available_bytes,
           missing_bytes=max(0, g.required_bytes - g.available_bytes), g.files, g.new_files)
    end for key in order]
    required = _checked_sum(g.required_bytes for g in filesystems)
    short = _checked_sum(g.missing_bytes for g in filesystems)
    (; context=String(context), sufficient=short == 0, required_bytes=required, missing_bytes=short,
       filesystems, files=collect(files), note=_DISK_NOTE)
end

"""
    InsufficientDiskSpaceError(report)

Raised before any output file or directory is created (or an existing
checkpoint is opened for writing) when `report` from `disk_space_report` has
a filesystem whose required bytes exceed its available bytes.
"""
struct InsufficientDiskSpaceError <: Exception
    report::Any
end
_gib(bytes) = string(round(bytes / 2.0^30; digits=3), " GiB")
function Base.showerror(io::IO, e::InsufficientDiskSpaceError)
    r = e.report
    print(io, "InsufficientDiskSpaceError: ", r.context, " needs ", r.required_bytes,
          " new bytes; missing ", r.missing_bytes, " bytes. No output was created and no existing checkpoint was opened for writing.")
    for g in r.filesystems
        g.missing_bytes > 0 || continue
        print(io, "\n  filesystem ", g.filesystem, " checked at ", g.anchor, ": needed ", g.required_bytes,
              " bytes (", _gib(g.required_bytes), "), available ", g.available_bytes, " bytes (", _gib(g.available_bytes),
              "), missing ", g.missing_bytes, " bytes (", _gib(g.missing_bytes), ") for ", g.new_files, " new files")
    end
    print(io, "\n  ", r.note)
end

"Plain-value form of a report for run summaries (TOML)."
function disk_space_summary(report)
    Dict{String,Any}("checked" => true, "sufficient" => report.sufficient, "required_bytes" => report.required_bytes,
        "missing_bytes" => report.missing_bytes, "note" => report.note,
        "filesystems" => [Dict{String,Any}("filesystem" => g.filesystem, "anchor" => g.anchor,
            "required_bytes" => g.required_bytes, "available_bytes" => g.available_bytes,
            "missing_bytes" => g.missing_bytes, "files" => g.files, "new_files" => g.new_files) for g in report.filesystems])
end
