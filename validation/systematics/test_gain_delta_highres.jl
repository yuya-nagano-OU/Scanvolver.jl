# Compare the new Float32 direct delta and two-run subtraction against the
# completed Float64 production maps at nside512, lmax1200, 30 arcmin.
using Scanvolver, Falcons, CUDA, HDF5, TOML, Test, LinearAlgebra
const EXT=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
const Checkpoints=EXT.PointingCheckpoints
fixture=abspath(ARGS[1])
output=abspath(ARGS[2]);mkpath(output)
device=length(ARGS)>2 ? parse(Int,ARGS[3]) : 0
CUDA.device!(device);CUDA.allowscalar(false)
inputs=joinpath(fixture,"inputs")
config(tag)=TOML.parse(Checkpoints.read_checkpoint_plan(joinpath(fixture,tag,"maps.h5")).provenance)["config"]
float32=config("gain_differential")
float32["convolution"]["precision"]="Float32"
delta=deepcopy(float32);delta["convolution"]["gain_output"]="delta"
nominal=config("gain_nominal");nominal["convolution"]["precision"]="Float32"
controls=(;device,band_rings=1,max_pixels=2048,coverage_block=32,chunk_capacity=1<<18,
    l_tile=16,sky_batch_size=1,workspace_limit=2<<30,device_budget_bytes=36<<30)
results=Dict{String,Any}()
maps=Dict{String,Any}()
pixels=nothing
for (name,cfg) in (("delta",delta),("signal",float32),("nominal",nominal))
    plan=plan_pointing_convolution(cfg,inputs;controls...)
    index=findfirst(b->b.first_ring==1024==b.last_ring,plan.blocks)
    @assert index!==nothing
    block=plan.blocks[index]
    global pixels
    current=block.first_pixel:block.last_pixel
    pixels===nothing ? (pixels=current) : (@assert pixels==current)
    target=joinpath(output,name)
    summary=convolve_pointing_to_hdf5(cfg,inputs,target;plan.options...,block_indices=[index],reclaim_per_band=false)
    h5open(joinpath(target,"maps.h5"),"r") do f
        @test f["block_completed"][index]==1
        maps[name]=f["map"][pixels,:,1]
    end
    results[name]=Dict("wall_seconds"=>summary["wall_seconds"],
        "operator_seconds"=>summary["timing_seconds"]["operators"],
        "moment_seconds"=>summary["timing_seconds"]["moments"],
        "operator_builds"=>summary["counts"]["operator_builds"])
    println(name," ",results[name]);flush(stdout)
end
reference(tag)=h5open(f->f["map"][pixels,:,1],joinpath(fixture,tag,"maps.h5"),"r")
exact=reference("gain_differential")-reference("gain_nominal")
oracle=h5open(f->f["gain_delta"][pixels,:],joinpath(fixture,"direct_gaussian_maps.h5"),"r")
exact=exact[:,2:3];oracle=oracle[:,2:3]
direct=maps["delta"][:,2:3]
subtract=(maps["signal"]-maps["nominal"])[:,2:3]
@test all(isfinite,direct) && all(isfinite,exact)
results["pixels"]=[first(pixels),last(pixels)]
results["reference_rms"]=norm(exact)/sqrt(length(exact))
results["float64_vs_oracle_relative_rms"]=norm(exact-oracle)/norm(oracle)
results["direct_relative_rms"]=norm(direct-exact)/norm(exact)
results["subtraction_relative_rms"]=norm(subtract-exact)/norm(exact)
@test results["direct_relative_rms"]<results["subtraction_relative_rms"]
@test results["direct_relative_rms"]<1e-3
@test results["delta"]["operator_builds"]==results["nominal"]["operator_builds"]
@test 2*results["delta"]["operator_builds"]==results["signal"]["operator_builds"]
open(io->TOML.print(io,results),joinpath(output,"comparison.toml"),"w")
println(results)
