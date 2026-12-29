"""
    PointingError(dx, dy)
    PointingError(; dx=0.0, dy=0.0)

Angular pointing offsets in radians along the detector-frame positive x and y
axes of the optical attitude `Rz(phi) * Ry(theta) * Rz(psi)`. For each hit,
right-compose the nominal attitude with the minimal rotation that displaces
the boresight by angular distance `hypot(dx, dy)` in this tangent direction.
This transports the entire beam, including its polarization orientation.

Each component can be a constant or a vector of offsets, with one entry per
sample. Use `build_pointing_error_scan_buffer` for original time-stream
vectors. For an existing buffer, explicitly bind pixel-ordered vectors with
`align_pointing_error`. The nominal pixels, polarization angles and
HWP phases are retained for mapmaking. Offsets are shared by the beams applied
to that scan.
"""
struct PointingError{X,Y}
    dx::X
    dy::Y

    function PointingError(dx::Union{Real,AbstractVector{<:Real}},
                           dy::Union{Real,AbstractVector{<:Real}})
        x = _pointing_offset_component(dx)
        y = _pointing_offset_component(dy)
        _pointing_error_extent(x, y)
        return new{typeof(x),typeof(y)}(x, y)
    end
end

PointingError(; dx=0.0, dy=0.0) = PointingError(dx, dy)

"""
    AlignedPointingError

Pointing offsets bound to the particular nominal scan buffer whose
pixel-ordered sample order they follow. Construct with
`build_pointing_error_scan_buffer` or `align_pointing_error`.
"""
struct AlignedPointingError{E<:PointingError,B}
    error::E
    buffer::B
end

const _BufferedPointingError = Union{Nothing,PointingError,AlignedPointingError}

function _pointing_offset_component(x::Real)
    value = Float64(x)
    isfinite(value) || throw(ArgumentError("pointing offsets must be finite"))
    return value
end

function _pointing_offset_component(x::AbstractVector)
    values = Vector{Float64}(x)
    all(isfinite, values) || throw(ArgumentError("pointing offsets must be finite"))
    return values
end

_pointing_offset_at(x::Float64, i) = x
_pointing_offset_at(x::Vector{Float64}, i) = x[i]

function _pointing_error_count(dx, dy)
    dx isa Float64 && dy isa Float64 && return nothing
    count = dx isa Vector ? length(dx) : length(dy)
    dy isa Vector && length(dy) != count &&
        throw(DimensionMismatch("pointing offset vectors must have equal lengths"))
    return count
end

function _pointing_error_extent(dx, dy)
    count = _pointing_error_count(dx, dy)
    extent = count === nothing ? hypot(dx, dy) : maximum(
        i -> hypot(_pointing_offset_at(dx, i), _pointing_offset_at(dy, i)),
        1:count; init=0.0,
    )
    isfinite(extent) && extent <= Float64(pi) || throw(ArgumentError(
        "pointing displacement must be finite and at most pi radians",
    ))
    return extent
end

_pointing_error_extent(error::PointingError) = _pointing_error_extent(error.dx, error.dy)

_check_pointing_error_samples(::Nothing, count) = nothing

function _check_pointing_error_samples(error::PointingError, count)
    expected = _pointing_error_count(error.dx, error.dy)
    expected === nothing || expected == count || throw(DimensionMismatch(
        "pointing error has $expected samples; expected $count",
    ))
    return nothing
end

"""
    align_pointing_error(buffer, error::PointingError) -> AlignedPointingError

Explicitly bind offsets that already follow this scan buffer's retained,
pixel-ordered samples. Use `build_pointing_error_scan_buffer` for
chronologically ordered samples. The resulting error can be applied only to
its associated buffer.
"""
function align_pointing_error(buffer,error::PointingError)
    _check_pointing_error_samples(error,buffer.stored_samples)
    return AlignedPointingError(error,buffer)
end

_pointing_error_for_buffer(::Nothing,buffer)=nothing

function _pointing_error_for_buffer(error::PointingError,buffer)
    _pointing_error_count(error.dx,error.dy)===nothing || throw(ArgumentError(
        "sampled pointing errors must be aligned with the scan buffer using build_pointing_error_scan_buffer or align_pointing_error",
    ))
    return error
end

function _pointing_error_for_buffer(aligned::AlignedPointingError,buffer)
    aligned.buffer===buffer || throw(ArgumentError("pointing error belongs to another scan buffer"))
    _check_pointing_error_samples(aligned.error,buffer.stored_samples)
    return aligned.error
end

"""
    pointing_error_beta_max(cp, error; precision=Float32)

Upper bound on the local Wigner rotation angle for a pointing-error scan.
This enlarges the nominal HEALPix centre-to-corner bound by the largest
angular displacement (using the triangle inequality). Use it as the
`beta_max` input to `estimate_kappa` when choosing a Fourier band for the
perturbed scan, and check convergence in kappa and Chebyshev order.
"""
function pointing_error_beta_max(cp::ConvolutionParams, error::PointingError;
                                 precision::Type=Float32)
    return _pointing_beta_max(cp, _pointing_error_extent(error); precision)
end

pointing_error_beta_max(cp::ConvolutionParams, aligned::AlignedPointingError;precision::Type=Float32) =
    pointing_error_beta_max(cp,aligned.error;precision)

function _pointing_beta_max(cp, offset; precision)
    nominal = automatic_beta_max(cp.nside_output; precision)
    iszero(offset) && return nominal

    angle = min(Float64(pi), Float64(nominal) + offset)
    margin = 64eps(Float64) + 8Float64(eps(precision)) * angle
    return nextfloat(precision(angle + margin))
end

_pointing_scan_plan(cp, ::Nothing; beta_order, precision) =
    automatic_scan_plan(cp; beta_order, precision)

_pointing_scan_plan(cp, error::PointingError; beta_order, precision) =
    _pointing_scan_plan(cp, _pointing_error_extent(error); beta_order, precision)

_pointing_scan_plan(cp, error::AlignedPointingError; beta_order, precision) =
    _pointing_scan_plan(cp,error.error;beta_order,precision)

function _pointing_scan_plan(cp, offset::Real; beta_order, precision)
    return ScanMomentPlan(
        kappa=cp.κ, nmax=calc_nmax(cp, cp.lstop), beta_order=beta_order,
        beta_max=_pointing_beta_max(cp, offset; precision), precision=precision,
    )
end

# Rz(a) Ry(r) Rz(-a) moves the +z boresight along (dx, dy) and transports
# the detector axes by the same rigid rotation.
function _pointing_offset_rotation(dx, dy)
    azimuth = atan(dy, dx)
    return Rzyz(azimuth, hypot(dx, dy), -azimuth)
end

function _rotate_signal_attitude!(angle::Angles, i, rotation)
    nominal = Rzyz(angle.α[i], angle.β[i], angle.γ[i])
    angle.α[i], angle.β[i], angle.γ[i] = euler_zyz_from_R(nominal * rotation)
    return nothing
end

_apply_pointing_error!(angle, ::Nothing, span) = nothing

function _apply_pointing_error!(angle::Angles, error::PointingError{Float64,Float64}, span)
    iszero(error.dx) && iszero(error.dy) && return nothing
    rotation = _pointing_offset_rotation(error.dx, error.dy)
    for i in eachindex(angle.β)
        _rotate_signal_attitude!(angle, i, rotation)
    end
    return nothing
end

function _apply_pointing_error!(angle::Angles, error::PointingError, span)
    for (i, sample) in enumerate(span)
        dx = _pointing_offset_at(error.dx, sample)
        dy = _pointing_offset_at(error.dy, sample)
        iszero(dx) && iszero(dy) && continue
        _rotate_signal_attitude!(angle, i, _pointing_offset_rotation(dx, dy))
    end
    return nothing
end

_select_pointing_offsets(x::Float64, indices) = x
_select_pointing_offsets(x::Vector{Float64}, indices) = x[indices]

"""
    build_pointing_error_scan_buffer(cp, error, chunks; kwargs...)
    build_pointing_error_scan_buffer(cp, error, phi, theta, psi; kwargs...)

Build a nominal `RingScanBuffer` and align the pointing error with the
retained, pixel-ordered samples. Vector offsets must correspond to the
original sample order across all chunks, including samples outside the
requested rings. All scan buffer keywords (including HWP inputs) are forwarded.

Returns a named tuple `(; buffer, pointing_error)`. Pass both to
`convolve_to_hdf5(cp, buffer, alm, blm; pointing_error, output_path)`.
"""
function build_pointing_error_scan_buffer(cp::ConvolutionParams, error::PointingError,
                                          scan...; kwargs...)
    count = _pointing_error_count(error.dx, error.dy)
    indices = count === nothing ? nothing : Int[]
    buffer = build_ring_scan_buffer(cp, scan...; _retained_indices=indices, kwargs...)
    _check_pointing_error_samples(error, buffer.processed_samples)
    aligned_error = indices === nothing ? error : align_pointing_error(buffer,PointingError(
        _select_pointing_offsets(error.dx, indices),
        _select_pointing_offsets(error.dy, indices),
    ))
    return (; buffer, pointing_error=aligned_error)
end

_write_pointing_error_provenance(file, ::Nothing) = nothing
_write_pointing_error_provenance(file,aligned::AlignedPointingError) =
    _write_pointing_error_provenance(file,aligned.error)

function _write_pointing_error_provenance(file, error::PointingError)
    attrs = attributes(file)
    attrs["pointing_error_model"] = "detector_frame_rigid_rotation"
    attrs["pointing_error_max_rad"] = _pointing_error_extent(error)
    for (axis, offsets) in (("dx", error.dx), ("dy", error.dy))
        if offsets isa Float64
            attrs["pointing_error_$(axis)_rad"] = offsets
        else
            attrs["pointing_error_$(axis)_sampled"] = true
        end
    end
    return nothing
end
