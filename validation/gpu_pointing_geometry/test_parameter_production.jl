using Scanvolver,Falcons,Test
const WP=Base.get_extension(Scanvolver,:ScanvolverFalconsExt).GPUWorkPlanning
@testset "production-resolution candidate shapes without GPU allocation" begin
    for (T,modes) in ((Float32,1),(Float32,5),(Float64,5))
        cp=ConvolutionParams(nside_output=512,lstart=0,lstop=1024,lmax=1024,numofsky=1,numofbeam=1,bnmax=34,κ=16)
        mp=automatic_scan_plan(cp;beta_order=16,precision=T)
        planned=WP.choose_execution_parameters(cp,mp,21;budget_bytes=24<<30,nsamples=fill(157680000,32),
            precision=T,hwp=modes>1,mode_limit=modes,moment_buffers=2modes,group_moment_buffers=modes)
        @test planned.work.estimated_peak_bytes<=24<<30
        @test first(planned.work.blocks).first_pixel==1 && last(planned.work.blocks).last_pixel==3145728
        @test all(a.last_pixel+1==b.first_pixel for (a,b) in zip(planned.work.blocks,planned.work.blocks[2:end]))
        @test max_indexable_l_tile(planned.cp,planned.work.max_pixels)>=planned.l_tile
        @test 1<=planned.sky_batch_size<=8 && 1<=planned.l_tile<=64
        @test length(planned.work.blocks)<3145728
    end
end
