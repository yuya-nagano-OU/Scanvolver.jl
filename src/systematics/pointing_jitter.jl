# An isbits GPU model keyed by a stable detector identity and a mission
# sample counter. No mutable RNG state or per-sample arrays enter the plan.
struct _SamplePointingError
    dx::Float64
    dy::Float64
    sigma_x::Float64
    sigma_y::Float64
    key::UInt64
    stream::UInt64
    sample_offset::Int64
end

const _POINTING_JITTER_RNG = "philox4x32_10_box_muller_v2"
const _POINTING_KEY_SCHEME = "sha256_v1(seed,sampling_rate_hz,time_origin_s,detector_name)"
const _POINTING_COUNTER_RULE = "floor_mission_sample_index_with_near_integer_snap"
const _POINTING_NORMAL_RADIUS_BOUND = sqrt(-2log(0x1.0p-53))

# Philox4x32-10 (Random123): two 32-bit key words and four counter words.
# The high 64 bits of the counter carry a separately hashed stream identity;
# the low 64 bits carry the signed mission sample index as a bit pattern.
@inline _pointing_low32(x::UInt64) = UInt32(x & 0xffffffff)
@inline _pointing_high32(x::UInt64) = UInt32(x >> 32)

@inline function _pointing_philox(counter::UInt64, stream::UInt64, key::UInt64)
    c0,c1 = _pointing_low32(counter),_pointing_high32(counter)
    c2,c3 = _pointing_low32(stream),_pointing_high32(stream)
    k0,k1 = _pointing_low32(key),_pointing_high32(key)
    for round in 1:10
        p0=UInt64(0xd2511f53)*UInt64(c0)
        p1=UInt64(0xcd9e8d57)*UInt64(c2)
        c0,c1,c2,c3 = _pointing_high32(p1) ⊻ c1 ⊻ k0, _pointing_low32(p1),
                      _pointing_high32(p0) ⊻ c3 ⊻ k1, _pointing_low32(p0)
        k0+=0x9e3779b9
        k1+=0xbb67ae85
    end
    return c0,c1,c2,c3
end

# Midpoints of 2^52 equal bins are exactly representable in Float64 and
# strictly inside (0,1). This preserves the bounded Box-Muller radius.
@inline _pointing_uniform(value::UInt64) =
    (Float64(value >> 12) + 0.5) * 0x1.0p-52

@inline _pointing_is_stochastic(::Nothing) = false
@inline _pointing_is_stochastic(error::_SamplePointingError) =
    !iszero(error.sigma_x) || !iszero(error.sigma_y)

@inline function _pointing_sample_offset(error::_SamplePointingError, sample::Integer)
    _pointing_is_stochastic(error) || return error.dx, error.dy
    index = error.sample_offset + Int64(sample-1)
    c0,c1,c2,c3 = _pointing_philox(reinterpret(UInt64,index),error.stream,error.key)
    u1 = _pointing_uniform((UInt64(c0)<<32) | UInt64(c1))
    u2 = _pointing_uniform((UInt64(c2)<<32) | UInt64(c3))
    radius = sqrt(-2log(u1))
    angle = 2pi*u2
    return error.dx + error.sigma_x*radius*cos(angle),
           error.dy + error.sigma_y*radius*sin(angle)
end

_pointing_sample_offset(::Nothing, sample::Integer) = (0.0,0.0)

# Triangle inequality, including the actual finite support of the uniform
# generator. The planner can reserve the interval before generating a hit.
_pointing_error_extent(::Nothing) = 0.0

function _pointing_error_extent(error::_SamplePointingError)
    mean_radius=hypot(error.dx,error.dy)
    spread=max(error.sigma_x,error.sigma_y)
    iszero(spread) && return mean_radius
    return nextfloat(mean_radius+spread*_POINTING_NORMAL_RADIUS_BOUND)
end

function _pointing_error_table(value;shared::Bool=false)
    value isa AbstractDict || throw(ArgumentError("pointing_error must be a TOML table"))
    allowed=("dx_rad","dy_rad","sigma_x_rad","sigma_y_rad","seed")
    all(key->key in allowed || (shared && key=="seeds"),keys(value)) || throw(ArgumentError(
        "pointing_error accepts dx_rad, dy_rad, sigma_x_rad, sigma_y_rad and seed; "*
        "the shared systematics.pointing_error table also accepts seeds",
    ))
    return value
end

_is_pointing_seed(seed)=seed isa Integer && !(seed isa Bool) && 0<=seed<=typemax(Int64)

"Seeds of `systematics.pointing_error.seeds`, one per output map, or nothing."
function _pointing_error_seeds(cfg)
    shared=_pointing_error_table(get(_systematics_table(cfg),"pointing_error",Dict{String,Any}());shared=true)
    haskey(shared,"seeds") || return nothing
    seeds=shared["seeds"]
    seeds isa AbstractVector && !isempty(seeds) && all(_is_pointing_seed,seeds) ||
        throw(ArgumentError("pointing_error.seeds must be a nonempty list of nonnegative signed 64-bit integers"))
    (haskey(shared,"seed") || any(d->haskey(get(d,"pointing_error",Dict{String,Any}()),"seed"),cfg["detector"])) &&
        throw(ArgumentError("give either pointing_error.seed or pointing_error.seeds"))
    _convolution_method(cfg)===:local_signal ||
        throw(ArgumentError("pointing_error.seeds requires convolution.method = local_signal"))
    return Vector{Int64}(seeds)
end

function _pointing_clock(scan)
    origin=Float64(get(scan,"start_time_simulation_s",0.0))
    rate=Float64(scan["sampling_rate_hz"])
    isfinite(origin) && isfinite(rate) && rate>0 ||
        throw(ArgumentError("pointing jitter requires a finite clock origin and positive sampling rate"))
    return iszero(origin) ? 0.0 : origin,rate
end

# The counter labels the sampling-clock bin containing the observation
# start, plus the sample's zero-based index. Snap near-integer products to
# the grid to absorb rounding when a time window is split at a sample.
function _pointing_sample_offset_index(detector,origin,rate)
    start=Float64(detector["start_time_s"])
    ticks=(start-origin)*rate
    isfinite(ticks) || throw(ArgumentError("pointing jitter start sample is not finite"))
    nearest=round(ticks)
    guard=min(0.25,8eps(Float64)*max(abs(start*rate),abs(origin*rate),abs(ticks),1))
    abs(ticks-nearest)<=guard && (ticks=nearest)
    try
        offset=floor(Int64,ticks)
        samples=floor(Int64,Float64(detector["duration_s"])*rate)
        samples>=0 || throw(ArgumentError("pointing jitter duration must be nonnegative"))
        Base.Checked.checked_add(offset,max(samples-1,0))
        return offset
    catch error
        error isa InexactError || error isa OverflowError || rethrow()
        throw(ArgumentError("pointing jitter sample counter is outside the signed 64-bit range"))
    end
end

function _pointing_stream_key(seed,name,rate,origin)
    # Stable SHA-256 encoding, independent of Julia's process-randomized
    # hash() and of the detector's position in the config array.
    digest=sha256("Scanvolver.pointing_jitter.v2\n$(Int64(seed))\n$(repr(rate))\n$(repr(origin))\n$name")
    word(bytes)=foldl((v,b)->(v<<8)|UInt64(b),bytes;init=UInt64(0))
    return word(@view digest[1:8]),word(@view digest[9:16])
end

function _pointing_error_model(settings, detector, scan)
    values=map(("dx_rad","dy_rad","sigma_x_rad","sigma_y_rad")) do key
        value=get(settings,key,0.0)
        value isa Real && !(value isa Bool) && isfinite(Float64(value)) ||
            throw(ArgumentError("pointing_error.$key must be a finite angle in radians"))
        Float64(value)
    end
    dx,dy,sigma_x,sigma_y=values
    sigma_x>=0 && sigma_y>=0 ||
        throw(ArgumentError("pointing jitter standard deviations must be nonnegative"))
    seed=get(settings,"seed",0)
    _is_pointing_seed(seed) ||
        throw(ArgumentError("pointing_error.seed must be a nonnegative signed 64-bit integer"))
    key=stream=UInt64(0);offset=Int64(0)
    if !iszero(sigma_x) || !iszero(sigma_y)
        name=get(detector,"name",nothing)
        name isa AbstractString && !isempty(name) ||
            throw(ArgumentError("pointing jitter requires a stable, nonempty detector name"))
        origin,rate=_pointing_clock(scan)
        key,stream=_pointing_stream_key(seed,name,rate,origin)
        offset=_pointing_sample_offset_index(detector,origin,rate)
    end
    error=_SamplePointingError(dx,dy,sigma_x,sigma_y,key,stream,offset)
    extent=_pointing_error_extent(error)
    isfinite(extent) && extent<=Float64(pi) ||
        throw(ArgumentError("pointing error bound must be finite and at most pi radians"))
    return iszero(extent) ? nothing : error
end

"Parse shared defaults and detector-local overrides once during problem setup."
function _on_the_fly_pointing_errors(cfg;seed=nothing)
    systematics=_systematics_table(cfg)
    defaults=_pointing_error_table(get(systematics,"pointing_error",Dict{String,Any}());shared=true)
    _pointing_error_seeds(cfg)
    scan=get(cfg,"scan",Dict{String,Any}())
    errors=map(cfg["detector"]) do detector
        overrides=_pointing_error_table(get(detector,"pointing_error",Dict{String,Any}()))
        settings=Dict{String,Any}(merge(defaults,overrides))
        seed===nothing || (settings["seed"]=seed)
        _pointing_error_model(settings,detector,scan)
    end
    names=[String(d["name"]) for (d,e) in zip(cfg["detector"],errors) if _pointing_is_stochastic(e)]
    allunique(names) || throw(ArgumentError("stochastic pointing errors require unique detector names"))
    return errors
end

"The pointing errors of all detectors for every seed of `pointing_error.seeds`, or nothing."
function _pointing_error_realizations(cfg)
    seeds=_pointing_error_seeds(cfg)
    seeds===nothing && return nothing
    errors=[_on_the_fly_pointing_errors(cfg;seed) for seed in seeds]
    any(_pointing_is_stochastic,first(errors)) ||
        throw(ArgumentError("pointing_error.seeds requires a nonzero sigma_x_rad or sigma_y_rad"))
    return errors
end

function _pointing_error_run_metadata(cfg, errors, bound)
    metadata=Dict{String,Any}("model"=>"detector_frame_rigid_rotation",
        "offset_bound_rad"=>bound,"rng"=>"none")
    if any(_pointing_is_stochastic,errors)
        origin,rate=_pointing_clock(cfg["scan"])
        metadata["rng"]=_POINTING_JITTER_RNG
        metadata["counter_origin_s"]=origin
        metadata["counter_sampling_rate_hz"]=rate
        metadata["counter_rule"]=_POINTING_COUNTER_RULE
        metadata["key_scheme"]=_POINTING_KEY_SCHEME
    end
    seeds=_pointing_error_seeds(cfg)
    seeds===nothing || (metadata["seeds"]=seeds)
    return metadata
end

function _write_pointing_error_run_metadata!(file, metadata)
    attrs=attributes(file)
    for (key,value) in metadata
        attrs["pointing_error_"*key]=value
    end
    return nothing
end

function _read_pointing_error_run_metadata(file)
    attrs=attributes(file)
    haskey(attrs,"pointing_error_model") || return nothing
    result=Dict{String,Any}()
    for key in ("model","offset_bound_rad","rng","counter_origin_s",
                "counter_sampling_rate_hz","counter_rule","key_scheme","seeds")
        name="pointing_error_"*key
        haskey(attrs,name) && (result[key]=read(attrs[name]))
    end
    # Legacy on-the-fly outputs used an ambiguous maximum name.
    haskey(result,"offset_bound_rad") ||
        (result["offset_bound_rad"]=read(attrs["pointing_error_max_rad"]))
    return result
end
