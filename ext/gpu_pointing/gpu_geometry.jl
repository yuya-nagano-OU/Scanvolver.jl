module GPUPointingGeometry

using CUDA, Falcons, Healpix
using ..FalconsDeviceAdapter

export PixelGrid, geometry_chunk, relative_zyz, free_chunk!, close!
import ..FalconsDeviceAdapter: close!

mutable struct PixelGrid
    resolution::Resolution
    theta::CuVector{Float64}
    phi::CuVector{Float64}
    device::CUDA.CuDevice
    closed::Bool
end

function PixelGrid(nside::Integer)
    resolution = Resolution(Int(nside))
    npix = 12 * Int(nside)^2
    theta, phi = zeros(npix), zeros(npix)
    for pixel in 1:npix
        theta[pixel], phi[pixel] = pix2angRing(resolution, pixel)
    end
    device_theta=nothing
    try
        device_theta=CuArray(theta)
        device_phi=CuArray(phi)
        return PixelGrid(resolution,device_theta,device_phi,CUDA.device(),false)
    catch
        device_theta===nothing || CUDA.unsafe_free!(device_theta)
        rethrow()
    end
end

function close!(grid::PixelGrid)
    grid.closed && return nothing
    previous = CUDA.device()
    try
        CUDA.device!(grid.device)
        CUDA.synchronize()
        CUDA.unsafe_free!(grid.theta)
        CUDA.unsafe_free!(grid.phi)
        grid.closed = true
    finally
        CUDA.device!(previous)
    end
    return nothing
end

"""
ZYZ residual of Rz(phi_center) Ry(theta_center) relative to a Falcons attitude.
Falcons defines psi from East towards North, so its quaternion frame must be
converted with R(q) Rz(-pi/2). This is a fixed frame conversion, not a detector
polarisation offset. Return the same canonical branch as Scanvolver's CPU path.
"""
@inline function relative_zyz(q, theta_center, phi_center; eps=1e-12)
    center = quat_rotation_z(phi_center) * quat_rotation_y(theta_center)
    residual = conj(center) * q * quat_rotation_z(-pi/2)
    # For ZYZ, (z,w) gives half(alpha+gamma), (-x,y) half(alpha-gamma).
    # Extract those invariants directly: separately taking atan from matrix
    # off-diagonals loses their correlation when beta is close to 0 or pi.
    s = hypot(residual.x,residual.y)
    c = hypot(residual.z,residual.w)
    sy = 2s*c/(s*s+c*c)
    wrap(x) = mod(x+pi,2pi)-pi
    if sy > eps
        sum_half = atan(residual.z,residual.w)
        difference_half = atan(-residual.x,residual.y)
        return wrap(sum_half+difference_half), 2atan(s,c), wrap(sum_half-difference_half)
    elseif c > s
        return 0.0, 0.0, wrap(2atan(residual.z,residual.w))
    else
        return 0.0, pi, wrap(2atan(residual.x,residual.y))
    end
end

@inline sample_index(first_sample::Integer,i)=first_sample+i-1

function geometry_kernel!(pixel, psi, alpha, beta, gamma, bad,
                          data, theta_center, phi_center, resolution, first_sample, detector, count, eta=nothing)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    while i <= count
        q = sample_quaternion(data, sample_index(first_sample,i), detector)
        theta, phi, orientation = Falcons.compute_pointing_and_orientation(q)
        mechanical=eta===nothing ? 0.0 : sample_hwp(data,sample_index(first_sample,i))
        eta===nothing || (eta[i]=mechanical)
        if isfinite(theta) && isfinite(phi) && isfinite(orientation) && isfinite(mechanical)
            p = pixel_index(resolution, theta, phi)
            a, b, g = relative_zyz(q, theta_center[p], phi_center[p])
            pixel[i] = p
            psi[i] = orientation
            alpha[i], beta[i], gamma[i] = a, b, g
        else
            bad[1] = Int32(1)
            pixel[i] = 0
            psi[i] = alpha[i] = beta[i] = gamma[i] = NaN
        end
        i += stride
    end
    return nothing
end

function allocate_geometry(n,has_hwp)
    owned=CuArray[]
    own(a)=(push!(owned,a);a)
    try
        out=(pixel=own(CuArray{Int}(undef,n)),psi=own(CuArray{Float64}(undef,n)),
             alpha=own(CuArray{Float64}(undef,n)),beta=own(CuArray{Float64}(undef,n)),gamma=own(CuArray{Float64}(undef,n)))
        has_hwp && (out=merge(out,(eta=own(CuArray{Float64}(undef,n)),)))
        bad=own(CUDA.zeros(Int32,1))
        return out,bad
    catch
        CUDA.synchronize();foreach(CUDA.unsafe_free!,owned);rethrow()
    end
end

"""
Generate one bounded time chunk on the GPU. Input transfers are the fixed scan
plan (once), the nside-dependent pixel centers (once), and, in interpolated mode,
the anchors of this chunk. No per-sample pointing or Euler arrays are uploaded.
All five returned arrays remain on the current device. This validation bridge
does not yet select time blocks for rings, group by pixel, or accumulate moments.
"""
function geometry_chunk(plan::DevicePlan, grid::PixelGrid, samples::UnitRange{Int}; detector::Int=1)
    FalconsDeviceAdapter.check_range(plan, samples, detector)
    grid.closed && throw(ArgumentError("pixel grid is closed"))
    CUDA.device() == grid.device || throw(ArgumentError("pixel grid is on another device"))
    n = length(samples)
    out,bad=allocate_geometry(n,plan.host.has_hwp)
    try
        device_block(plan, samples, detector) do data
            @cuda threads=256 blocks=min(cld(n,256),65535) geometry_kernel!(
                out.pixel, out.psi, out.alpha, out.beta, out.gamma, bad, data,
                grid.theta, grid.phi, grid.resolution, first(samples), detector, n,
                hasproperty(out,:eta) ? out.eta : nothing)
        end
        Array(bad)[1] == 0 || error("non-finite generated pointing")
        return out
    catch
        free_chunk!(out)
        rethrow()
    finally
        CUDA.unsafe_free!(bad)
    end
end

function free_chunk!(chunk)
    foreach(CUDA.unsafe_free!, values(chunk))
    return nothing
end

end
