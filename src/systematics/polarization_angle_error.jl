# Common analyzer angle error at fixed optical attitude. The actual beam
# rotates in polarization space before the HWP response is prepared.
function _polarization_angle_table(value)
    value isa AbstractDict || throw(ArgumentError("polarization_angle_error must be a TOML table"))
    all(==("angle_rad"),keys(value)) ||
        throw(ArgumentError("polarization_angle_error supports angle_rad"))
    return value
end

function _on_the_fly_polarization_angles(cfg)
    shared=_polarization_angle_table(get(_systematics_table(cfg),"polarization_angle_error",Dict()))
    map(cfg["detector"]) do detector
        local_settings=_polarization_angle_table(get(detector,"polarization_angle_error",Dict()))
        angle=get(local_settings,"angle_rad",get(shared,"angle_rad",0.0))
        angle isa Real && !(angle isa Bool) && isfinite(Float64(angle)) ||
            throw(ArgumentError("polarization_angle_error.angle_rad must be finite"))
        iszero(angle) ? 0.0 : Float64(angle)
    end
end

function _polarization_angle_delta_output(cfg)
    output=get(get(cfg,"convolution",Dict()),"polarization_angle_output","signal")
    output in ("signal","delta") ||
        throw(ArgumentError("polarization_angle_output must be signal or delta"))
    return output=="delta"
end

function _polarization_angle_beam(beam,angle::Float64;delta::Bool=false)
    !delta && iszero(angle) && return beam
    # Compute cos(2angle)-1 without cancellation in the delta beam.
    s,c=sincos(angle)
    sine=2s*c
    cosine=delta ? -2s*s : 1-2s*s
    out=similar(beam,promote_type(eltype(beam),Float64))
    if delta
        out[1,:].=0
    else
        out[1,:].=view(beam,1,:)
    end
    e=view(beam,2,:);b=view(beam,3,:)
    out[2,:].=cosine.*e.-sine.*b
    out[3,:].=sine.*e.+cosine.*b
    return out
end

function _polarization_angle_run_metadata(cfg,angles)
    delta=_polarization_angle_delta_output(cfg)
    delta || any(!iszero,angles) || return nothing
    Dict{String,Any}("model"=>"analyzer_polarization_rotation_v1",
        "angle_rad"=>angles,"output"=>delta ? "delta" : "signal")
end

function _write_polarization_angle_metadata!(file,metadata)
    attrs=attributes(file)
    for (key,value) in metadata
        name="polarization_angle_error_"*key
        if haskey(attrs,name)
            read(attrs[name])==value || throw(ArgumentError("checkpoint polarization angle metadata differs"))
        else
            attrs[name]=value
        end
    end
end

function _read_polarization_angle_metadata(file)
    attrs=attributes(file)
    haskey(attrs,"polarization_angle_error_model") || return nothing
    Dict{String,Any}(key=>read(attrs["polarization_angle_error_"*key]) for key in ("model","angle_rad","output"))
end
