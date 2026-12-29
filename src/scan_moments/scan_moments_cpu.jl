function _check_scan_moment_angles(
    plan::ScanMomentPlan,
    angles::Angles,
)
    angles.num >= 0 || throw(ArgumentError(
        "angles.num must be non-negative",
    ))
    angles.num == length(angles.α) == length(angles.β) ==
        length(angles.γ) == length(angles.ψ) ||
        throw(DimensionMismatch(
            "Angles fields have inconsistent lengths",
        ))
    for beta in angles.β
        _scaled_beta(plan, beta)
    end
    return nothing
end

"""
    scan_moments_cpu(plan, angles; hwp_mode=:constant, demodulate_hwp=false) -> Array

Scan moments of one pixel, computed on the CPU. `plan` is a [`ScanMomentPlan`](@ref) and
`angles` the [`Angles`](@ref) of the pixel.

The result has the axes `(scan_weight, beta_mode, q, n)`: the scan weights are 1 and
`exp(2iψ)`, `beta_mode` numbers the Chebyshev polynomials in `β`, `q` runs over
`-kappa:kappa` and `n` over `-nmax:nmax`. Every moment is an average over the samples of the pixel.

With a HWP, `hwp_mode` multiplies each sample by the modulation of one beam component
(`:constant`, `:cos2`, `:sin2`, `:cos4` or `:sin4` of the HWP angle `η`), and
`demodulate_hwp=true` replaces the second scan weight by `exp(2i(ψ + 2η))`.
"""
function scan_moments_cpu(
    plan::ScanMomentPlan{T},
    angles::Angles;
    hwp_mode::Symbol=:constant,
    demodulate_hwp::Bool=false,
) where {T<:_CHEBYSHEV_PRECISIONS}
    _check_scan_moment_angles(plan, angles)
    _check_hwp_moment_inputs((angles,), hwp_mode, demodulate_hwp)
    moments = zeros(
        Complex{T},
        2,
        plan.beta_order,
        2 * plan.kappa + 1,
        2 * plan.nmax + 1,
    )
    iszero(angles.num) && return moments

    chebyshev = Vector{T}(undef, plan.beta_order)
    inverse_hits = inv(T(angles.num))
    @inbounds for sample_index in 1:angles.num
        alpha = T(angles.α[sample_index])
        alpha_plus_gamma = alpha + T(angles.γ[sample_index])
        psi = T(demodulate_hwp ? _nominal_pol_angle(angles, sample_index) : angles.ψ[sample_index])
        modulation = hwp_mode === :constant ? one(T) : T(_hwp_modulation(hwp_mode, angles.η[sample_index]))
        _chebyshev_values!(
            chebyshev,
            plan,
            angles.β[sample_index],
        )

        for (n_index, n) in enumerate(-plan.nmax:plan.nmax)
            n_phase = T(n) * alpha_plus_gamma
            for (q_index, q) in enumerate(-plan.kappa:plan.kappa)
                spin0_phase = cis(T(q) * alpha + n_phase)
                spin2_phase = spin0_phase * cis(T(2) * psi)
                for beta_index in 1:plan.beta_order
                    weight = (chebyshev[beta_index] * inverse_hits) * modulation
                    moments[1, beta_index, q_index, n_index] +=
                        weight * spin0_phase
                    moments[2, beta_index, q_index, n_index] +=
                        weight * spin2_phase
                end
            end
        end
    end
    return moments
end
