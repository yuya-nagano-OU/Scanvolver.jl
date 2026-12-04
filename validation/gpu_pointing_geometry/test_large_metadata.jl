using Scanvolver,Falcons,HDF5,Test,SHA
ext=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
cp0=ConvolutionParams(nside_output=512,lstart=0,lstop=1024,lmax=1024,numofsky=2,numofbeam=1,bnmax=30,κ=16)
mp=automatic_scan_plan(cp0;beta_order=16,precision=Float64)
plan=ext.GPUWorkPlanning.plan_pixel_blocks(cp0,mp;band_rings=16,max_pixels=73,budget_bytes=8<<30)
output=only(ARGS);mkpath(output)
@testset "large sparse output metadata without full-map allocation" begin
    @test length(plan.blocks)>40000
    provenance="fixture = true\n#"*repeat("x",3<<20)
    fingerprint=bytes2hex(sha256(provenance));path=joinpath(output,"maps.h5")
    w=ext.PointingCheckpoints.open_checkpoint(path,12*512^2,1,21,plan.blocks,fingerprint,provenance)
    w.state[1]=UInt8(3);ext.PointingCheckpoints.close_checkpoint!(w)
    @test filesize(path)<10<<20
    h5open(path) do f
        @test read(HDF5.attributes(f)["provenance_toml"])==provenance
        @test length(f["block_completed"])==length(plan.blocks)
    end
    x=read_pointing_hdf5(path;pixels=1:73,skies=1:2,require_complete=false)
    @test size(x.map)==(73,3,2)
    @test all(isnan,x.map)
    @test !any(x.committed_pixels)
end
