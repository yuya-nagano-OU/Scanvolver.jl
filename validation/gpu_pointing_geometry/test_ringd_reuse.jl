using Scanvolver,Falcons,HDF5,TOML,Test
ext=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
config,inputs,reference,output=ARGS
cfg=TOML.parsefile(config)
cp0=ConvolutionParams(nside_output=32,lstart=0,lstop=64,lmax=64,numofsky=1,numofbeam=1,bnmax=4,κ=8)
mp=automatic_scan_plan(cp0;beta_order=8,precision=Float64)
plan=ext.GPUWorkPlanning.plan_pixel_blocks(cp0,mp;band_rings=1,max_pixels=73)
indices=findall(b->b.first_ring==64 && b.last_ring==64,plan.blocks)
@testset "ringD reuse across sky batches and split pixels" begin
    @test length(indices)==2
    summary=convolve_pointing_to_hdf5(cfg,inputs,output;band_rings=1,max_pixels=73,block_indices=indices,sky_batch_size=1,coverage_block=32)
    @test !summary["complete"]
    @test summary["counts"]["ringd_builds"]==1
    pixels=plan.blocks[first(indices)].first_pixel:plan.blocks[last(indices)].last_pixel
    actual=read_pointing_hdf5(joinpath(output,"maps.h5");pixels,require_complete=false)
    expected=h5read(joinpath(reference,"maps.h5"),"map")[pixels,:,:]
    @test all(actual.committed_pixels)
    @test isfinite.(actual.map)==isfinite.(expected)
    valid=isfinite.(expected)
    @test maximum(abs.(actual.map[valid]-expected[valid]))/maximum(abs.(expected[valid]))<1e-10
end
