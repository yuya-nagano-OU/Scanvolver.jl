const _MEASURED_POINTING_POLICY = "measured_joint_beta_uniform_wigner_v2"
const _DEFAULT_POINTING_WIGNER_ATOL = 1e-5
# A fixed, small upward rounding grid makes the computed interval stable
# across independent GPU prepasses, even at Float64 precision.
const _POINTING_BETA_GRID = 0x1.0p-32

function _pointing_wigner_tolerance(settings)
    atol = get(settings, "pointing_wigner_atol", _DEFAULT_POINTING_WIGNER_ATOL)
    atol isa Real && !(atol isa Bool) && isfinite(Float64(atol)) && 0 < Float64(atol) < 1 ||
        throw(ArgumentError("pointing_wigner_atol must be finite and in (0,1)"))
    return Float64(atol)
end

"""
Uniform absolute bounds for the Wigner-d band and interpolation over
[0,beta_max]. Each off-diagonal element of the rotation generator has
magnitude at most (l+1/2)/2. For q=|M-n|, counting the generator paths of
length q+2r bounds the magnitude of the omitted element by

    y^q / q! * exp(y^2/(q+1)),  y=(l+1/2)*beta/2.

This decreases with q once q+1>y. For first-kind N-node Chebyshev
interpolation, the derivative norm of order N is at most l^N; the node
polynomial on [0,beta] gives the remainder bound 2*(l*beta/4)^N/N!.
Both bounds use lstop and hold throughout the interval and all retained
beam orders. The tolerance controls analytic approximation, not roundoff
or relative map accuracy.
"""
function _pointing_wigner_requirements(cp, beta_max, atol)
    l = cp.lstop
    iszero(l) && return (;kappa=0, beta_order=1)
    beta = Float64(beta_max)
    log_atol = log(atol)
    y = (Float64(l) + 0.5) * beta / 2
    max_q = l + calc_nmax(cp, l)
    kappa = max_q
    for q in 1:max_q
        q + 1 > y || continue
        log_bound = q*log(y) - loggamma(Float64(q)+1) + y^2/(q+1)
        if log_bound <= log_atol
            kappa = q-1
            break
        end
    end
    x = Float64(l)*beta/4
    beta_order = 1
    while log(2.0) + beta_order*log(x) - loggamma(Float64(beta_order)+1) > log_atol
        beta_order += 1
    end
    return (;kappa, beta_order)
end

function _pointing_requested_orders(settings)
    kappa, order = settings["kappa"], settings["beta_order"]
    kappa = kappa == "auto" ? 0 : kappa
    order = order == "auto" ? 1 : order
    kappa isa Integer && !(kappa isa Bool) && kappa>=0 ||
        throw(ArgumentError("kappa must be a nonnegative integer or auto"))
    order isa Integer && !(order isa Bool) && order>0 ||
        throw(ArgumentError("beta_order must be a positive integer or auto"))
    return Int(kappa), Int(order)
end

function _pointing_accuracy_plan(cp, configured_order, beta_max, atol; precision)
    requirements = _pointing_wigner_requirements(cp, beta_max, atol)
    geometry = ConvolutionParams(cp; κ=max(cp.κ, requirements.kappa))
    plan = ScanMomentPlan(kappa=geometry.κ, nmax=calc_nmax(geometry, geometry.lstop),
        beta_order=max(Int(configured_order), requirements.beta_order),
        beta_max=beta_max, precision=precision)
    return geometry, plan
end

function _measured_pointing_beta(observed::Real, bound::T) where {T<:_CHEBYSHEV_PRECISIONS}
    isfinite(observed) && 0 <= observed <= Float64(bound) ||
        throw(ArgumentError("measured beta is outside the conservative interval [0,$bound]"))
    rounded = max(_POINTING_BETA_GRID, ceil(Float64(observed)/_POINTING_BETA_GRID)*_POINTING_BETA_GRID)
    # Guard the regenerated device geometry and conversion to compute precision.
    margin = 64eps(Float64) + 8Float64(eps(T))*rounded
    return min(bound, nextfloat(T(rounded + margin)))
end

function _pointing_reservation(cp, mp, atol)
    return Dict{String,Any}("policy"=>_MEASURED_POINTING_POLICY,
        "beta_max_bound"=>Float64(mp.beta_max), "kappa_cap"=>cp.κ,
        "beta_order_cap"=>mp.beta_order, "wigner_atol"=>atol)
end

function _measured_pointing_plan(requested_cp, configured_order, reserved_cp, reserved_mp,
                                 atol, observed)
    beta = _measured_pointing_beta(observed, reserved_mp.beta_max)
    cp, mp = _pointing_accuracy_plan(requested_cp, configured_order, beta, atol;
                                    precision=typeof(beta))
    cp.κ <= reserved_cp.κ && mp.beta_order <= reserved_mp.beta_order ||
        error("measured pointing parameters exceed the conservative memory reservation")
    info = Dict{String,Any}("policy"=>_MEASURED_POINTING_POLICY,
        "observed_beta_max"=>Float64(observed), "beta_max"=>Float64(mp.beta_max),
        "beta_max_bound"=>Float64(reserved_mp.beta_max),
        "kappa"=>cp.κ, "beta_order"=>mp.beta_order, "wigner_atol"=>atol,
        "kappa_requested"=>requested_cp.κ, "beta_order_requested"=>Int(configured_order))
    return cp, mp, info
end

function _restore_pointing_plan(requested_cp, configured_order, reserved_cp, reserved_mp,
                                atol, recorded)
    recorded isa AbstractDict && haskey(recorded,"observed_beta_max") ||
        throw(ArgumentError("invalid saved measured pointing plan"))
    cp, mp, expected = _measured_pointing_plan(requested_cp, configured_order,
        reserved_cp, reserved_mp, atol, recorded["observed_beta_max"])
    recorded == expected || throw(ArgumentError("saved measured pointing parameters differ from the configured policy"))
    return cp, mp, expected
end
