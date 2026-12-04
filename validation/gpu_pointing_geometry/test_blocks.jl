using CUDA,Falcons,Scanvolver,Healpix,Test,TOML
include("falcons_adapter.jl");include("gpu_geometry.jl");include("gpu_moments.jl");include("gpu_blocks.jl")
using .FalconsDeviceAdapter,.GPUPointingGeometry,.GPURawMoments,.GPUTimeBlocks
output=only(ARGS);mkpath(output)
ispath(joinpath(output,"blocks_summary.toml")) && error("refusing overwrite")
CUDA.device!(0);CUDA.allowscalar(false);assert_pinned_environment()
scan,inst=satellite_preset(:LiteBIRD)
det=DetectorInfo(name="A",sampling_rate_hz=1.0,quat=detector_quat(deg2rad(4.0),0.0))
# Not a multiple of any selected block size: exercise the partial last block.
obs=Observation(scan,inst,det;start_time_s=0.125,duration_s=86417.0)
dp=DevicePlan(obs);grid=PixelGrid(32)
cpu,_=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
cpupixel=[ang2pixRing(grid.resolution,cpu[1,k],cpu[2,k]) for k in 1:obs.n_samples]
cp=ConvolutionParams(nside_output=32,lstart=0,lstop=64,lmax=64,numofsky=1,numofbeam=1,bnmax=4,κ=8)
mp=automatic_scan_plan(cp;beta_order=8,precision=Float64)
metrics=Dict{String,Any}()
@testset "coverage and sparse GPU regeneration" begin
    for block_size in (32,128,512)
        table=build_coverage(dp,grid,block_size)
        @test length(table.minimum_pixel)==cld(obs.n_samples,block_size)
        for j in eachindex(table.minimum_pixel)
            ids=((j-1)*block_size+1):min(j*block_size,obs.n_samples)
            @test table.minimum_pixel[j]==minimum(cpupixel[ids])
            @test table.maximum_pixel[j]==maximum(cpupixel[ids])
        end
        # Include the partial tail and a large gap in a manual sparse batch.
        ids=Int32[1,3,length(table.minimum_pixel)]
        chunk=geometry_blocks(dp,grid,ids,block_size)
        ref=reduce(vcat,[collect(((j-1)*block_size+1):min(j*block_size,obs.n_samples)) for j in ids])
        try
            @test Array(chunk.pixel)==cpupixel[ref]
            @test maximum(abs.(mod.(Array(chunk.psi).-cpu[3,ref].+pi,2pi).-pi))<=1e-12
        finally
            free_chunk!(chunk)
        end
        firstp,_=ring_pixel_range(cp,40);_,lastp=ring_pixel_range(cp,43);pixels=firstp:lastp
        ids=selected_blocks(table,dp,grid,pixels)
        expected=findall(p->p in pixels,cpupixel)
        @test all(k->Int32((k-1)÷block_size+1) in ids,expected)
        whole=RawMomentState(mp,pixels);sparse=RawMomentState(mp,pixels)
        try
            chunk=geometry_chunk(dp,grid,1:obs.n_samples)
            try;add_chunk!(whole,chunk);finally;free_chunk!(chunk);end
            for start in 1:(dp.max_chunk_samples÷block_size):length(ids)
                batch=ids[start:min(start+dp.max_chunk_samples÷block_size-1,length(ids))]
                chunk=geometry_blocks(dp,grid,batch,block_size)
                try;add_chunk!(sparse,chunk);finally;free_chunk!(chunk);end
            end
            @test Array(whole.hits)==Array(sparse.hits)
            denom=reshape(max.(Array(whole.hits),1),1,1,1,1,:)
            err=maximum(abs.(Array(whole.sums).-Array(sparse.sums))./denom)
            @test err<=1e-12
            metrics["block_$(block_size)"]=Dict("selected_blocks"=>length(ids),"total_blocks"=>length(table.minimum_pixel),"moment_error"=>err)
        finally;free!(whole);free!(sparse);end
    end
    table=build_coverage(dp,grid,128)
    other=DevicePlan(Observation(scan,inst,det;start_time_s=100.0,duration_s=86417.0))
    try
        @test_throws ArgumentError selected_blocks(table,other,grid,1:128)
    finally;close!(other);end
    @test_throws ArgumentError geometry_blocks(dp,grid,Int32[3,1],128)
    @test_throws ArgumentError geometry_blocks(dp,grid,Int32[1,1],128)
    @test_throws ArgumentError geometry_blocks(dp,grid,Int32[0],128)
    @test_throws ArgumentError geometry_blocks(dp,grid,Int32[],128)
end
metrics["status"]="passed"
open(joinpath(output,"blocks_summary.toml"),"w") do io;TOML.print(io,metrics);end
close!(dp);close!(grid)
