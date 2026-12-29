# Fractional signal gain. The nominal mapmaking weights and normal matrix
# stay independent of the instrumental gain.
struct _GainLaw
    offset::Float64
    drift_per_s::Float64
    amplitude::Float64
    frequency_hz::Float64
    phase_rad::Float64
end

struct _SampleGainError
    plus::_GainLaw
    minus::_GainLaw
    start_time::Float64
    dt::Float64
end

@inline _gain_perturbation(law::_GainLaw,t) =
    law.offset+law.drift_per_s*t+(iszero(law.amplitude) ? 0.0 :
        law.amplitude*sin(2pi*law.frequency_hz*t+law.phase_rad))

@inline _same_gain_law(a::_GainLaw,b::_GainLaw) =
    a.offset==b.offset && a.drift_per_s==b.drift_per_s &&
    a.amplitude==b.amplitude && a.frequency_hz==b.frequency_hz && a.phase_rad==b.phase_rad

# A pure differential constant/linear gain has no mean perturbation.
# Avoid building its zero mean-gain operator in delta-output mode.
@inline _gain_mean_is_zero(::Nothing)=true
@inline _gain_mean_is_zero(error::_SampleGainError)=
    iszero(error.plus.offset+error.minus.offset) &&
    iszero(error.plus.drift_per_s+error.minus.drift_per_s) &&
    iszero(error.plus.amplitude) && iszero(error.minus.amplitude)

@inline _gain_has_difference(::Nothing)=false
@inline _gain_has_difference(error::_SampleGainError)=!_same_gain_law(error.plus,error.minus)
@inline _gain_sample_weights(::Nothing,sample,delta=false)=(delta ? 0.0 : 1.0,0.0)
@inline function _gain_sample_weights(error::_SampleGainError,sample,delta=false)
    t=error.start_time+(sample-1)*error.dt
    a=_gain_perturbation(error.plus,t)
    b=_same_gain_law(error.plus,error.minus) ? a : _gain_perturbation(error.minus,t)
    mean=a/2+b/2
    return delta ? mean : 1+mean,a/2-b/2
end

function _gain_delta_output(cfg)
    output=get(get(cfg,"convolution",Dict()),"gain_output","signal")
    output in ("signal","delta") || throw(ArgumentError("gain_output must be signal or delta"))
    return output=="delta"
end

function _systematics_table(cfg)
    table=get(cfg,"systematics",Dict{String,Any}())
    table isa AbstractDict || throw(ArgumentError("systematics must be a TOML table"))
    all(key->key in ("pointing_error","gain_error","polarization_angle_error"),keys(table)) ||
        throw(ArgumentError("unknown systematics key; supported keys are pointing_error, gain_error and polarization_angle_error"))
    return table
end

function _gain_table(value;pair=false,members=true)
    value isa AbstractDict || throw(ArgumentError("gain_error must be a TOML table"))
    allowed=("offset","drift_per_s","amplitude","frequency_hz","phase_rad")
    all(key->key in allowed || (pair && members && key in ("plus","minus")),keys(value)) ||
        throw(ArgumentError("invalid gain_error key; plus/minus tables require detector_pair"))
    return value
end

function _gain_law(settings,t0,t1)
    values=map(("offset","drift_per_s","amplitude","frequency_hz","phase_rad")) do key
        value=get(settings,key,0.0)
        value isa Real && !(value isa Bool) && isfinite(Float64(value)) ||
            throw(ArgumentError("gain_error.$key must be finite"))
        Float64(value)
    end
    law=_GainLaw(values...)
    law.amplitude>=0 && law.frequency_hz>=0 ||
        throw(ArgumentError("gain_error amplitude and frequency_hz must be nonnegative"))
    iszero(law.amplitude) || law.frequency_hz>0 ||
        throw(ArgumentError("nonzero gain amplitude requires positive frequency_hz"))
    lo=min(law.offset+law.drift_per_s*t0,law.offset+law.drift_per_s*t1)-law.amplitude
    hi=max(law.offset+law.drift_per_s*t0,law.offset+law.drift_per_s*t1)+law.amplitude
    isfinite(lo) && isfinite(hi) && lo>-1 && isfinite(2pi*law.frequency_hz*max(abs(t0),abs(t1))+abs(law.phase_rad)) ||
        throw(ArgumentError("gain_error must keep the signal gain finite and positive throughout the observation"))
    return law
end

_gain_is_zero(law::_GainLaw)=iszero(law.offset)&&iszero(law.drift_per_s)&&iszero(law.amplitude)

function _on_the_fly_gain_errors(cfg)
    systematics=_systematics_table(cfg)
    pair=get(get(cfg,"convolution",Dict()),"detector_pair","none")!="none"
    defaults=_gain_table(get(systematics,"gain_error",Dict{String,Any}());pair)
    map(cfg["detector"]) do detector
        overrides=_gain_table(get(detector,"gain_error",Dict{String,Any}());pair)
        isempty(defaults) && isempty(overrides) && return nothing
        origin,rate=_pointing_clock(cfg["scan"])
        t0=Float64(detector["start_time_s"])-origin
        duration=Float64(detector["duration_s"])
        isfinite(t0) && isfinite(duration) && duration>=0 ||
            throw(ArgumentError("gain_error requires finite observation times and nonnegative duration"))
        common=merge(defaults,overrides)
        function member(name)
            shared=_gain_table(get(defaults,name,Dict{String,Any}());members=false)
            local_settings=_gain_table(get(overrides,name,Dict{String,Any}());members=false)
            shadowed=setdiff(intersect(keys(overrides),keys(shared)),keys(local_settings))
            isempty(shadowed) || @warn "Shared gain member overrides detector-local scalar" detector=detector["name"] member=name keys=collect(shadowed)
            law=_gain_law(merge(common,shared,local_settings),t0,t0+duration)
            if !iszero(law.amplitude) && law.frequency_hz>rate/2
                @warn "Gain modulation exceeds the sampling Nyquist frequency" detector=detector["name"] member=name
            end
            if abs(law.drift_per_s)*max(abs(t0),abs(t0+duration))>1
                @warn "Gain drift over the configured time origin exceeds unity" detector=detector["name"] member=name
            end
            law
        end
        plus=member("plus")
        minus=pair ? member("minus") : plus
        _gain_is_zero(plus) && _gain_is_zero(minus) && return nothing
        if !haskey(cfg["scan"],"start_time_simulation_s") &&
                any(law->!iszero(law.drift_per_s)||!iszero(law.amplitude),(plus,minus))
            @warn "Time-variable gain uses an implicit mission time origin of zero" detector=detector["name"]
        end
        _SampleGainError(plus,minus,t0,inv(rate))
    end
end

function _gain_run_metadata(cfg,errors)
    delta=_gain_delta_output(cfg)
    delta || any(!isnothing,errors) || return nothing
    metadata=Dict{String,Any}("model"=>"fractional_signal_gain_v1",
        "time_origin_s"=>Float64(get(cfg["scan"],"start_time_simulation_s",0.0)),
        "sampling_rate_hz"=>Float64(cfg["scan"]["sampling_rate_hz"]),
        "pair_difference"=>any(_gain_has_difference,errors))
    delta && (metadata["output"]="delta")
    return metadata
end

function _write_gain_run_metadata!(file,metadata)
    attrs=attributes(file)
    for (key,value) in metadata
        name="gain_error_"*key
        if haskey(attrs,name)
            read(attrs[name])==value || throw(ArgumentError("checkpoint gain metadata differs"))
        else
            attrs[name]=value
        end
    end
end

function _read_gain_run_metadata(file)
    attrs=attributes(file)
    haskey(attrs,"gain_error_model") || return nothing
    metadata=Dict{String,Any}(key=>read(attrs["gain_error_"*key]) for key in ("model","time_origin_s","sampling_rate_hz","pair_difference"))
    haskey(attrs,"gain_error_output") && (metadata["output"]=read(attrs["gain_error_output"]))
    return metadata
end
