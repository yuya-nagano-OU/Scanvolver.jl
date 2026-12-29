module PointingHWPConfig
using Scanvolver,Falcons
export hwp_enabled,observation_hwp,prepare_detector_beam,detector_pair_mode
function detector_pair_mode(cfg)
    mode=Symbol(get(cfg["convolution"],"detector_pair","none"))
    mode in (:none,:qpair,:upair) || throw(ArgumentError("convolution.detector_pair must be none, qpair or upair"))
    mode
end
function hwp_enabled(cfg)
    mode=cfg["scan"]["hwp"]
    mode in ("none","ideal","mueller","fourier") || throw(ArgumentError("unknown HWP response"))
    mode!="none"
end
function observation_hwp(cfg,det)
    hwp_enabled(cfg) || return nothing
    h=cfg["hwp"]
    speed=Float64(h["angular_speed_radpsec"])
    phase=Float64(get(h,"start_angle_rad",0.0))+Float64(get(det,"hwp_angle_offset_rad",0.0))
    isfinite(speed) && isfinite(phase) || throw(ArgumentError("HWP speed and phase must be finite"))
    # The supplied mechanical angle is in this detector's beam focal plane.
    # An instrument-to-detector angle offset must be supplied explicitly.
    IdealHWP(ang_speed_radpsec=speed,start_angle_rad=phase)
end
function matrix4(rows)
    length(rows)==4 && all(row->length(row)==4,rows) || throw(DimensionMismatch("Mueller table must be 4x4"))
    permutedims(reduce(hcat,Float64.(row) for row in rows))
end
function harmonic(h,key)
    haskey(h,key) || return nothing
    table=h[key]
    (amplitude=matrix4(table["amplitude"]),phase=matrix4(table["phase"]))
end
prepare_detector_beam(cp,beam::AbstractMatrix,cfg;kwargs...) =
    prepare_detector_beam(cp,[beam],cfg;kwargs...)
function prepare_detector_beam(cp,beams::AbstractVector,cfg;precision=Float64)
    hwp_enabled(cfg) || return prepare_blm(cp,beams;precision)
    h=cfg["hwp"];mode=cfg["scan"]["hwp"]
    lowell=Symbol(get(h,"lowell_hwp","shifted"))
    if mode=="ideal"
        return prepare_hwp_blm(cp,beams;precision,lowell_hwp=lowell,include_constant=true)
    elseif mode=="mueller"
        return prepare_hwp_blm(cp,beams;precision,mueller=matrix4(h["mueller"]),lowell_hwp=lowell,include_constant=true)
    else
        return prepare_hwp_blm(cp,beams;precision,mueller_0f=matrix4(h["mueller_0f"]),
                               mueller_2f=harmonic(h,"mueller_2f"),mueller_4f=harmonic(h,"mueller_4f"),lowell_hwp=lowell,include_constant=true)
    end
end
end
