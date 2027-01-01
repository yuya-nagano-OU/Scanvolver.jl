"""
    read_pointing_hdf5(path; pixels=:, skies=:, require_complete=true) -> NamedTuple

Read a `maps.h5` file written by [`convolve_pointing_to_hdf5`](@ref) or
[`merge_pointing_hdf5`](@ref). Falcons and a GPU are not needed.

`pixels` (1-based, RING order) and `skies` select ranges such as `1:1024`; `:` reads all.
An unfinished file raises an `ArgumentError`. With `require_complete=false` it is read
anyway: pixels that were not computed are `false` in `committed_pixels`, `NaN` in `map`
and zero in the other fields.

The fields of the result, with `χ = ψ`, or `ψ + 2η` behind a HWP, are

- `map`: I, Q and U, with the axes `(pixel, I/Q/U, sky)`. Unsolved pixels are `NaN`.
- `hits`: number of samples, `(pixel, detector)`.
- `weight_sum`: sum of the detector weights over the samples, `(pixel,)`.
- `h2`, `h4`: weighted means of `exp(2iχ)` and `exp(4iχ)`, `(pixel,)`.
- `inverse_condition`: reciprocal condition number of the map solution, `(pixel,)`.
- `weighted_rhs`: weighted sums of the signal and of the signal times `exp(2iχ)`,
  `(pixel, 2, sky)`.
- `detector_psi2_sum`, `detector_psi4_sum`: sums of `exp(2iχ)` and `exp(4iχ)` for each
  detector, `(pixel, detector)`.
- `detector_hwp_modes`: HWP response used for each detector.
- `committed_pixels`, `block_completed`, `block_hits_verified`, `run_state`: completion
  records.
- `provenance`, `fingerprint`: record of the configuration, inputs and source.
"""
function read_pointing_hdf5(path::AbstractString;pixels=Colon(),skies=Colon(),require_complete::Bool=true)
    h5open(path,"r") do file
        attrs=attributes(file)
        (;state,done,verified)=_pointing_completion(file;require_complete)
        npix,_,nsky=size(file["map"])
        pr=_pointing_range(pixels,npix,"pixels");_pointing_range(skies,nsky,"skies")
        committed=_committed_pixels(file,done,pr)
        m=file["map"][pixels,:,skies];rhs=file["weighted_rhs"][pixels,:,skies]
        hits=file["hits"][pixels,:];p2=file["detector_psi2_sum"][pixels,:];p4=file["detector_psi4_sum"][pixels,:]
        weight=file["weight_sum"][pixels];h2=file["h2"][pixels];h4=file["h4"][pixels];ic=file["inverse_condition"][pixels]
        bad=.!committed
        m[bad,:,:].=NaN;rhs[bad,:,:].=0;hits[bad,:].=0;p2[bad,:].=0;p4[bad,:].=0
        weight[bad].=0;h2[bad].=0;h4[bad].=0;ic[bad].=0
        modes=haskey(file,"detector_hwp_modes") ? read(file["detector_hwp_modes"]) : fill("unknown",size(hits,2))
        return (;detector_hwp_modes=modes,map=m,weighted_rhs=rhs,hits,detector_psi2_sum=p2,detector_psi4_sum=p4,weight_sum=weight,h2,h4,inverse_condition=ic,
                committed_pixels=committed,block_completed=done,block_hits_verified=verified,run_state=state,
                provenance=read(attrs["provenance_toml"]),fingerprint=read(attrs["run_fingerprint"]))
    end
end

"Check the schema and completion records of an open combined-map file."
function _pointing_completion(file;require_complete::Bool)
    attrs=attributes(file)
    haskey(attrs,"schema") && read(attrs["schema"])=="Scanvolver.pointing_combined_hdf5.v1" ||
        throw(ArgumentError("not a supported on-the-fly combined-map output"))
    state=only(read(file["run_state"]));done=read(file["block_completed"])
    verified=haskey(file,"block_hits_verified") ? read(file["block_hits_verified"]) : nothing
    if verified!==nothing
        length(verified)==length(done) && all(in((0,1)),verified) || throw(ArgumentError("invalid hit-verification records"))
        all((done.==0).|(verified.==1)) || throw(ArgumentError("committed pixel block has no independent hit verification"))
    end
    state in (0,1,2,3) && all(in((0,1)),done) || throw(ArgumentError("invalid completion code"))
    require_complete && !(state==1 && all(==(1),done)) &&
        throw(ArgumentError("pointing output is failed, partial or uncommitted"))
    return (;state,done,verified)
end

function _pointing_range(selection,n,label)
    selection isa Colon && return 1:n
    selection isa AbstractUnitRange{<:Integer} && !isempty(selection) && 1<=first(selection)<=last(selection)<=n ||
        throw(ArgumentError("$label must be : or a nonempty contiguous in-bounds range"))
    return selection
end

"Whether each pixel of the range belongs to a committed block."
function _committed_pixels(file,done,pr)
    committed=falses(length(pr));blocks=read(file["pixel_blocks"])
    size(blocks)==(length(done),4) || throw(DimensionMismatch("invalid pixel block layout"))
    for i in eachindex(done)
        done[i]==1 || continue
        lo=max(first(pr),blocks[i,3]);hi=min(last(pr),blocks[i,4])
        lo<=hi && (committed[(lo-first(pr)+1):(hi-first(pr)+1)].=true)
    end
    return committed
end
