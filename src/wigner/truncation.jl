"""
    calc_Mmax(cp, l) -> Int

Largest `abs(M)` kept at multipole `l`: `min(cp.κ + cp.bnmax, l)`.
"""
@inline function calc_Mmax(cp, l::Integer)
    return min(cp.κ + cp.bnmax, Int(l))
end

"""
    calc_nmax(cp, l) -> Int

Largest beam order `abs(n)` kept at multipole `l`: `min(cp.bnmax, l)`.
"""
@inline function calc_nmax(cp, l::Integer)
    return min(cp.bnmax, Int(l))
end
