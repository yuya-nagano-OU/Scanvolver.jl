# Direct finite Wigner sum, independent of the Chebyshev table, local Euler
# split, FFT and GPU recurrence. This oracle is deliberately restricted to l<=8.
function hwp_test_wignerd(l, m, n, theta)
    prefactor = sqrt(Float64(factorial(l+m) * factorial(l-m)) *
                     Float64(factorial(l+n) * factorial(l-n)))
    return sum((-1.0)^k * prefactor /
        (Float64(factorial(l+m-k)) * factorial(k) * factorial(n-m+k) * factorial(l-n-k)) *
        cos(theta/2)^(2l+m-n-2k) * sin(theta/2)^(n-m+2k)
        for k in max(0,m-n):min(l+m,l-n))
end

function hwp_test_direct_tod(cp, rawsky, prepared, phi, theta, psi, eta)
    sky = prepare_alm(cp, rawsky)
    tod = zeros(ComplexF64, length(phi), cp.numofbeam)
    for i in eachindex(phi), l in cp.lstart:cp.lstop
        a = alm_slice(sky, l)
        nmax = min(prepared.effective_bnmax, l)
        for (mode, component) in zip(prepared.modes, prepared.components)
            b = blm_slice(component, l)
            modulation = Scanvolver._hwp_modulation(mode, eta[i])
            for m in -l:l, n in -nmax:nmax
                rotation = hwp_test_wignerd(l,m,n,theta[i]) * cis(m*phi[i]+n*psi[i]) * modulation
                for s in 1:3, beam in 1:cp.numofbeam
                    tod[i,beam] += (s == 1 ? 1.0 : 0.5) * a[s][1,m+l+1] *
                        b[s][n+nmax+1,beam] * rotation
                end
            end
        end
    end
    return tod
end

# Independent Rodrigues rotation of a detector-frame tangent displacement.
function pointing_test_rotation(dx, dy)
    radius = hypot(dx, dy)
    iszero(radius) && return Matrix{Float64}(I, 3, 3)
    x, y = -dy / radius, dx / radius
    cross = [0.0 0.0 y; 0.0 0.0 -x; -y x 0.0]
    return I + sin(radius) * cross + (1 - cos(radius)) * cross^2
end

