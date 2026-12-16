using CUDA,Falcons,Scanvolver,HDF5,TOML,Test,LinearAlgebra
include("falcons_adapter.jl");include("gpu_geometry.jl");include("gpu_moments.jl");include("gpu_blocks.jl");include("on_the_fly.jl")
using .GPUOnTheFly,.StreamingSkyBank
config,inputs,references,output=ARGS
cfg=TOML.parsefile(config);mkpath(output)
CUDA.device!(0);CUDA.allowscalar(false)
raw=h5read(joinpath(inputs,"sky_alm.h5"),"alm_teb")
coeff=[1.0 0 2 0 .25;0 1 0 -.5 .75]
combined=cat([raw[:,:,1]*coeff[1,s]+raw[:,:,2]*coeff[2,s] for s in 1:5]...;dims=3)
newinputs=joinpath(output,"five_skies");mkdir(newinputs)
h5write(joinpath(newinputs,"sky_alm.h5"),"alm_teb",combined)
symlink(joinpath(inputs,"beam_alm.h5"),joinpath(newinputs,"beam_alm.h5"))
reference=h5read(joinpath(references,"t2a_r2/t2a_maps.h5"),"distinct_route_a")
expected=cat([reference[:,:,1]*coeff[1,s]+reference[:,:,2]*coeff[2,s] for s in 1:5]...;dims=3)
metrics=Dict{String,Any}()
@testset "bounded harmonic bank and operator reuse" begin
    baseline=nothing;baseline_counts=nothing
    bank=H5SkyBank(joinpath(newinputs,"sky_alm.h5"),64)
    @test bank.nsky==5
    @test collect(sky_batches(bank,2))==[1:2,3:4,5:5]
    @test_throws ArgumentError sky_batches(bank,0)
    @test_throws DimensionMismatch H5SkyBank(bank.path,63)
    for batch in (5,2,1)
        case=joinpath(output,"batch_$batch")
        summary=convolve_case(cfg,newinputs,case;band_rings=16,coverage_block=32,sky_batch_size=batch,reclaim_per_band=false)
        cp(config,joinpath(case,"config.toml"))
        m=h5read(joinpath(case,"maps.h5"),"map");rhs=h5read(joinpath(case,"maps.h5"),"weighted_rhs")
        @test isfinite.(m)==isfinite.(expected)
        errors=[maximum(abs.(m[:,q,s][isfinite.(expected[:,q,s])]-expected[:,q,s][isfinite.(expected[:,q,s])]))/maximum(abs.(expected[:,q,s][isfinite.(expected[:,q,s])])) for q in 1:3,s in 1:5]
        @test maximum(errors)<1e-10
        @test summary["complete"]
        @test summary["footprint_payload_bytes"]["max_sky_batch_count"]==batch
        @test summary["counts"]["sky_batch_uploads"]==length(summary["bands"])*cld(5,batch)
        @test summary["footprint_payload_bytes"]["max_sky_bank_bytes"]==(2*64+1)*3*batch*65*16
        if baseline===nothing
            baseline=rhs;baseline_counts=summary["counts"]
        else
            @test maximum(abs.(rhs-baseline))/maximum(abs.(baseline))<1e-12
            @test summary["counts"]["operator_builds"]==baseline_counts["operator_builds"]
            @test summary["counts"]["moment_states"]==baseline_counts["moment_states"]
            @test summary["counts"]["generated_samples"]==baseline_counts["generated_samples"]
        end
        metrics["batch_$batch"]=Dict("max_map_error"=>maximum(errors),"wall_seconds"=>summary["wall_seconds"],
            "gpu_bank_bytes"=>summary["footprint_payload_bytes"]["max_sky_bank_bytes"],"counts"=>summary["counts"])
    end
    bad=copy(combined);bad[:,:,5].=NaN
    path=joinpath(output,"partially_bad.h5");h5write(path,"alm_teb",bad)
    bank=H5SkyBank(path,64)
    cp1=ConvolutionParams(nside_output=32,lstart=0,lstop=64,lmax=64,numofsky=1,numofbeam=1,bnmax=4,κ=8)
    @test load_sky_batch(bank,cp1,1:1) isa PreparedAlm
    @test_throws ArgumentError load_sky_batch(bank,cp1,5:5)
    @test_throws BoundsError load_sky_batch(bank,cp1,6:6)
    @test_throws DimensionMismatch load_sky_batch(bank,cp1,1:2)
end
open(joinpath(output,"sky_bank_summary.toml"),"w") do io;TOML.print(io,metrics);end
