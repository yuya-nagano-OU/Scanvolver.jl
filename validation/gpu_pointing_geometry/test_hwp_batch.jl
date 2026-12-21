using Scanvolver,Falcons,CUDA,Random,Test,TOML
const RM=Base.get_extension(Scanvolver,:ScanvolverFalconsExt).GPURawMoments
output=only(ARGS);mkpath(output);CUDA.device!(parse(Int,get(ENV,"P2_TEST_DEVICE","0")));CUDA.allowscalar(false)
Random.seed!(20261202);metrics=Dict{String,Any}()
@testset "fused HWP components share geometry and bases" begin
 for T in (Float64,Float32), modes in ([:constant,:cos4,:sin4],[:constant,:cos2,:sin2,:cos4,:sin4]),method in (:direct,:gemm)
    cp=ConvolutionParams(nside_output=32,lstart=0,lstop=64,lmax=64,numofsky=1,numofbeam=1,bnmax=4,κ=4)
    plan=automatic_scan_plan(cp;beta_order=6,precision=T);pixels=101:107;n=513
    host=(pixel=rand(98:110,n),alpha=(rand(n).-0.5).*2pi,beta=rand(n).*Float64(plan.beta_max),gamma=(rand(n).-0.5).*2pi,
          psi=(rand(n).-0.5).*2pi,eta=rand(n).*2pi)
    chunk=map(CuArray,host)
    batch=RM.RawMomentBatch(plan,pixels;modes,demodulate_hwp=true)
    references=[RM.RawMomentState(plan,pixels;hwp_mode=mode,demodulate_hwp=true) for mode in modes]
    try
        result=RM.add_chunk!(batch,chunk;method,workspace_limit=1<<30)
        @test result.selected_hits==count(in(pixels),host.pixel)
        errors=Float64[]
        for (state,reference) in zip(batch.states,references)
            RM.add_chunk!(reference,chunk;method,workspace_limit=1<<30)
            denominator=reshape(max.(Array(reference.hits),1),1,1,1,1,:)
            error=maximum(abs.(Array(state.sums).-Array(reference.sums))./denominator)
            push!(errors,error);@test error<(T==Float64 ? 1e-12 : 3e-6)
        end
        @test Array(first(batch.states).hits)==Array(first(references).hits)
        @test maximum(abs.(Array(first(batch.states).psi2).-Array(first(references).psi2)))<1e-12
        @test maximum(abs.(Array(first(batch.states).psi4).-Array(first(references).psi4)))<1e-12
        if method==:gemm
            @test result.workspace_bytes<=1<<30
            RM.reset_batch!(batch)
            @test_throws ArgumentError RM.add_chunk!(batch,chunk;method=:gemm,workspace_limit=0)
            @test all(==(0),Array(first(batch.states).hits))
            direct=RM.add_chunk!(batch,chunk;method=:auto,workspace_limit=0)
            @test direct.method==:direct
        end
        metrics["$(T)_$(length(modes))_$(method)"]=Dict("errors"=>errors,"workspace_bytes"=>result.workspace_bytes)
    finally
        RM.free!(batch);foreach(RM.free!,references);foreach(CUDA.unsafe_free!,values(chunk))
    end
 end
end
open(io->TOML.print(io,metrics;sorted=true),joinpath(output,"summary.toml"),"w")
