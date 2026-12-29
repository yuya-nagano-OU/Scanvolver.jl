module PointingCheckpoints
using HDF5,SHA,TOML,Scanvolver
export open_checkpoint,close_checkpoint!,commit_block!,run_fingerprint,store_expected_hits!,read_checkpoint_plan
export read_pointing_science,write_pointing_science!

"Hash actual input bytes and numerical source, independent of file timestamps."
function run_fingerprint(cfg,input_dir,blocks,settings)
    hashes=Dict{String,Any}()
    for name in ("sky_alm.h5","beam_alm.h5")
        hashes[name]=open(io->bytes2hex(sha256(io)),joinpath(input_dir,name))
    end
    source=Dict{String,String}()
    for dir in ("src","ext")
        for (base,_,files) in walkdir(joinpath(pkgdir(Scanvolver),dir))
            for file in files
                endswith(file,".jl") || continue
                path=joinpath(base,file)
                source[relpath(path,pkgdir(Scanvolver))]=bytes2hex(sha256(read(path)))
            end
        end
    end
    block_array=[[b.first_ring,b.last_ring,b.first_pixel,b.last_pixel] for b in blocks]
    provenance=Dict("config"=>cfg,"inputs_sha256"=>hashes,"source_sha256"=>source,
                    "blocks"=>block_array,"settings"=>settings,"julia_version"=>string(VERSION))
    description=sprint(io->TOML.print(io,provenance;sorted=true))
    return bytes2hex(sha256(description)),description
end

const POINTING_SCIENCE_ATTRIBUTE = "pointing_science_toml"

function read_pointing_science(file)
    attrs=HDF5.attributes(file)
    haskey(attrs,POINTING_SCIENCE_ATTRIBUTE) || return nothing
    envelope=TOML.parse(read(attrs[POINTING_SCIENCE_ATTRIBUTE]))
    payload=envelope["payload"]
    bytes2hex(sha256(payload))==envelope["sha256"] ||
        throw(ArgumentError("saved measured pointing plan digest differs"))
    return TOML.parse(payload)
end

function write_pointing_science!(file, science)
    attrs=HDF5.attributes(file)
    haskey(attrs,POINTING_SCIENCE_ATTRIBUTE) && throw(ArgumentError("measured pointing plan is already recorded"))
    payload=sprint(io->TOML.print(io,science;sorted=true))
    envelope=Dict("payload"=>payload,"sha256"=>bytes2hex(sha256(payload)))
    attrs[POINTING_SCIENCE_ATTRIBUTE]=sprint(io->TOML.print(io,envelope;sorted=true))
    HDF5.flush(file)
    return nothing
end

"Read only the authenticated block layout and tile needed to plan a resume."
function read_checkpoint_plan(path)
    isfile(path) || throw(ArgumentError("cannot resume missing output"))
    h5open(path,"r") do file
        attrs=HDF5.attributes(file)
        read(attrs["schema"])=="Scanvolver.pointing_combined_hdf5.v1" ||
            throw(ArgumentError("unsupported checkpoint schema"))
        provenance=read(attrs["provenance_toml"])
        bytes2hex(sha256(provenance))==read(attrs["run_fingerprint"]) ||
            throw(ArgumentError("invalid checkpoint provenance digest"))
        recorded=TOML.parse(provenance);rows=recorded["blocks"]
        !isempty(rows) && all(row->length(row)==4 && all(x->x isa Integer && !(x isa Bool),row),rows) ||
            throw(ArgumentError("invalid saved pixel block records"))
        layout=permutedims(reduce(hcat,Int.(row) for row in rows))
        read(file["pixel_blocks"])==layout || throw(ArgumentError("checkpoint pixel block layout differs from provenance"))
        tile=recorded["settings"]["l_tile"]
        tile isa Integer && !(tile isa Bool) && tile>0 || throw(ArgumentError("invalid saved l tile"))
        blocks=[(;first_ring=row[1],last_ring=row[2],first_pixel=row[3],last_pixel=row[4]) for row in eachrow(layout)]
        science=read_pointing_science(file)
        committed=count(==(1),read(file["block_completed"]))
        (;blocks,l_tile=Int(tile),provenance,fingerprint=read(attrs["run_fingerprint"]),science,committed)
    end
end

struct CheckpointWriter{D}
    file::HDF5.File
    ds::D
    state::HDF5.Dataset
    done::HDF5.Dataset
    hits::HDF5.Dataset
    valid::HDF5.Dataset
    expected::Union{Nothing,HDF5.Dataset}
    verified::Union{Nothing,HDF5.Dataset}
    prepass::Union{Nothing,HDF5.Dataset}
end

function require_early_allocation(dataset)
    properties=HDF5.get_create_properties(dataset)
    try
        properties.alloc_time==:early || throw(ArgumentError(
            "checkpoint uses incremental chunk allocation; create a new output instead of resuming this legacy checkpoint"))
    finally
        close(properties)
    end
    nothing
end

function open_checkpoint(path,npix,ndet,nsky,blocks,fingerprint,provenance;resume=false,verify_hits::Bool=false)
    present=ispath(path)
    present && !resume && throw(ArgumentError("output already exists; explicit resume is required"))
    !present && resume && throw(ArgumentError("cannot resume missing output"))
    if present
        # Even opening a damaged HDF5 file in r+ can truncate its tail on
        # close. Reject incompatible/corrupt checkpoints before a write open.
        inspected=_open_checkpoint(path,npix,ndet,nsky,blocks,fingerprint,provenance;present,verify_hits,read_only=true)
        close_checkpoint!(inspected)
    end
    _open_checkpoint(path,npix,ndet,nsky,blocks,fingerprint,provenance;present,verify_hits)
end

function _open_checkpoint(path,npix,ndet,nsky,blocks,fingerprint,provenance;present::Bool,verify_hits::Bool,read_only::Bool=false)
    file=h5open(path,present ? (read_only ? "r" : "r+") : "w");handles=HDF5.Dataset[]
    keep(d)=(push!(handles,d);d)
    try
        attrs=HDF5.attributes(file)
        layout=permutedims(reduce(hcat,([b.first_ring,b.last_ring,b.first_pixel,b.last_pixel] for b in blocks)))
        # One schema table drives creation and Scanvolver's disk-space estimate.
        schema=Dict(d.name=>d for d in Scanvolver.pointing_checkpoint_datasets(npix,ndet,nsky,length(blocks);verify_hits=true))
        create(name;kwargs...)=(d=schema[name];create_dataset(file,name,d.eltype,d.dims;chunk=d.chunk,alloc_time=:early,kwargs...))
        if present
            haskey(attrs,"run_fingerprint") && read(attrs["run_fingerprint"])==fingerprint ||
                throw(ArgumentError("resume input, configuration, source or block plan does not match"))
            haskey(file,"pixel_blocks") && read(file["pixel_blocks"])==layout || throw(ArgumentError("resume pixel block layout differs"))
        else
            attrs["schema"]="Scanvolver.pointing_combined_hdf5.v1"
            attrs["run_fingerprint"]=fingerprint;attrs["provenance_toml"]=provenance
            attrs["run_state_codes"]="0=running,1=complete,2=failed,3=partial"
            attrs["map_julia_axes"]="pixel,stokes,sky";attrs["map_disk_axes"]="sky,stokes,pixel"
            file["pixel_blocks"]=layout
            file["run_state"]=UInt8[0]
            file["block_completed"]=zeros(UInt8,length(blocks))
            file["block_selected_hits"]=zeros(Int64,length(blocks))
            file["block_valid_pixels"]=zeros(Int64,length(blocks))
            if verify_hits
                created=create("prepass_expected_hits");close(created)
                file["prepass_completed"]=zeros(UInt8,ndet)
                file["block_hits_verified"]=zeros(UInt8,length(blocks))
                attrs["hit_verification"]="independent full-scan prepass, exact integer per-detector/per-pixel-block counts"
            end
        end
        # Growing a chunk index during writes/flush can leave addresses beyond
        # the recorded file end after SIGKILL. Allocate all chunks up front.
        dataset(name;kwargs...)=keep(present ? file[name] : create(name;kwargs...))
        names=("map","hits","detector_psi2_sum","detector_psi4_sum","weighted_rhs","weight_sum","h2","h4","inverse_condition")
        ds=NamedTuple{(:map,:hits,:det_psi2,:det_psi4,:rhs,:weight,:h2,:h4,:ic)}(
            Tuple(dataset(name;(name=="map" ? (;fill_value=NaN) : (;))...) for name in names))
        all(size(d)==schema[name].dims for (d,name) in zip(values(ds),names)) || throw(DimensionMismatch("invalid checkpoint dataset shape"))
        foreach(require_early_allocation,values(ds))
        state=keep(file["run_state"]);done=keep(file["block_completed"])
        hits=keep(file["block_selected_hits"]);valid=keep(file["block_valid_pixels"])
        length(done)==length(hits)==length(valid)==length(blocks) || throw(DimensionMismatch("invalid checkpoint block records"))
        all(in((0,1)),read(done)) || throw(ArgumentError("invalid block completion code"))
        verify_hits && !haskey(file,"prepass_expected_hits") && throw(ArgumentError("missing prepass verification records"))
        expected=verified=prepass=nothing
        if haskey(file,"prepass_expected_hits")
            expected=keep(file["prepass_expected_hits"]);verified=keep(file["block_hits_verified"]);prepass=keep(file["prepass_completed"])
            require_early_allocation(expected)
            size(expected)==(length(blocks),ndet) && length(verified)==length(blocks) && length(prepass)==ndet || throw(DimensionMismatch("invalid hit-verification records"))
            flags=read(verified)
            all(in((0,1)),flags) && all(in((0,1)),read(prepass)) || throw(ArgumentError("invalid hit-verification flags"))
            all((read(done).==0).|(flags.==1)) || throw(ArgumentError("committed block has no independent hit verification"))
        end
        if !present
            attrs["checkpoint_chunk_allocation"]="early"
            HDF5.flush(file)
        end
        return CheckpointWriter(file,ds,state,done,hits,valid,expected,verified,prepass)
    catch
        foreach(close,handles);close(file);rethrow()
    end
end

"Commit only after all maps and statistics in this block have reached HDF5."
function store_expected_hits!(writer,detector,hits)
    writer.expected===nothing && throw(ArgumentError("checkpoint has no independent hit verification"))
    length(hits)==size(writer.expected,1) && all(>=(0),hits) || throw(ArgumentError("invalid prepass counts"))
    if writer.prepass[detector]==1
        writer.expected[:,detector]==hits || throw(ArgumentError("saved prepass counts changed during resume or merge"))
    else
        writer.expected[:,detector]=hits
        HDF5.flush(writer.file)
        writer.prepass[detector]=UInt8(1);HDF5.flush(writer.file)
    end
    nothing
end

function commit_block!(writer,index,hits,valid;hit_checked::Bool=false)
    if writer.verified!==nothing
        hit_checked || throw(ArgumentError("pixel block must pass independent hit verification before commit"))
        all(==(1),read(writer.prepass)) || throw(ArgumentError("prepass is incomplete"))
        sum(writer.expected[index,:])==hits || throw(ArgumentError("block hit total differs from independent prepass"))
        writer.verified[index]=UInt8(1)
    end
    writer.hits[index]=hits;writer.valid[index]=valid
    HDF5.flush(writer.file)
    writer.done[index]=UInt8(1)
    HDF5.flush(writer.file)
end
function close_checkpoint!(writer)
    foreach(close,values(writer.ds))
    foreach(close,(writer.state,writer.done,writer.hits,writer.valid))
    for d in (writer.expected,writer.verified,writer.prepass);d===nothing || close(d);end
    close(writer.file)
end
end
