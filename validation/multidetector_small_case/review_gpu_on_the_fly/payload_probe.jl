# Claude review: how many pixels fit per block for the representative setting
# (nside 512, lmax 1024, bnmax 30, kappa 16, beta_order 16), using Codex planner.
using Scanvolver, Falcons, CUDA
const SV = Scanvolver
const EXT = Base.get_extension(Scanvolver, :ScanvolverFalconsExt)
cp = ConvolutionParams(nside_output=512, lstart=0, lstop=1024, lmax=1024, numofsky=2, numofbeam=1, bnmax=30, κ=16)
mp = automatic_scan_plan(cp; beta_order=16, precision=Float64)
println("Mmax=", SV.calc_Mmax(cp, cp.lstop), " nmax=", mp.nmax)
gib(x) = round(Float64(x) / 2^30; digits=2)
for p in (1, 64, 1024, 2048)
    e = EXT.GPUWorkPlanning.payload_estimate(cp, mp, p; l_tile=8)
    println("p=$p total=$(gib(e.total)) GiB fixed=$(gib(e.fixed)) operator=$(gib(e.operator)) moments=$(gib(e.moments)) tiles=$(gib(e.tile_arrays))")
end
for budget in (12 << 30, 38 << 30)
    w = EXT.GPUWorkPlanning.plan_pixel_blocks(cp, mp; band_rings=1, budget_bytes=budget, l_tile=8)
    println("budget=$(gib(budget)) GiB -> max_pixels=", w.max_pixels, " blocks=", length(w.blocks), " l_tile=", w.l_tile)
end
println("ring length at equator = ", 4 * 512)
