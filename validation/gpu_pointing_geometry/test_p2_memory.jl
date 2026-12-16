using Scanvolver,Falcons,Test
const WP=Base.get_extension(Scanvolver,:ScanvolverFalconsExt).GPUWorkPlanning
@testset "fused and grouped buffers force bounded production pixel splits" begin
    cp=ConvolutionParams(nside_output=512,lstart=0,lstop=1024,lmax=1024,numofsky=2,numofbeam=1,bnmax=34,κ=16)
    mp=automatic_scan_plan(cp;beta_order=16,precision=Float64);budget=38<<30
    single=WP.plan_pixel_blocks(cp,mp;band_rings=1,budget_bytes=budget,hwp=true,moment_buffers=1,verify_hits=true)
    fused=WP.plan_pixel_blocks(cp,mp;band_rings=1,budget_bytes=budget,hwp=true,moment_buffers=10,verify_hits=true)
    @test single.max_pixels>=2048
    @test fused.max_pixels<2048
    @test single.estimated_peak_bytes<=budget && fused.estimated_peak_bytes<=budget
    @test all(a.last_pixel+1==b.first_pixel for (a,b) in zip(fused.blocks,fused.blocks[2:end]))
    @test first(fused.blocks).first_pixel==1 && last(fused.blocks).last_pixel==12*512^2
    @test_throws ArgumentError WP.plan_pixel_blocks(cp,mp;budget_bytes=1<<20,hwp=true,moment_buffers=10)
end
