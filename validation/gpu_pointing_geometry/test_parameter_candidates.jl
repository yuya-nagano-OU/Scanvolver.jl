using Scanvolver,Falcons,Test
const WP=Base.get_extension(Scanvolver,:ScanvolverFalconsExt).GPUWorkPlanning
@testset "bounded execution candidates and independent partition counts" begin
    for T in (Float64,Float32),hwp in (false,true)
        cp=ConvolutionParams(nside_output=8,lstart=0,lstop=16,lmax=16,numofsky=1,numofbeam=1,bnmax=2,κ=4)
        mp=automatic_scan_plan(cp;beta_order=4,precision=T)
        common=(;budget_bytes=1<<30,nsamples=[86400,20000],precision=T,hwp,
            moment_buffers=hwp ? 10 : 2,group_moment_buffers=hwp ? 5 : 1,mode_limit=hwp ? 5 : 1)
        a=WP.choose_execution_parameters(cp,mp,3;common...)
        b=WP.choose_execution_parameters(cp,mp,3;common...)
        @test a.work.blocks==b.work.blocks && a.l_tile==b.l_tile && a.proxy==b.proxy
        @test a.work.estimated_peak_bytes<=1<<30
        @test a.estimate.total==a.work.estimated_peak_bytes
        @test a.workspace_limit==64<<20
        @test a.chunk_capacity>=a.coverage_block && a.chunk_capacity%a.coverage_block==0
        @test 1<=a.sky_batch_size<=3
        @test a.feasible_candidates>0
        @test first(a.work.blocks).first_pixel==1 && last(a.work.blocks).last_pixel==768
        @test sum(b.last_pixel-b.first_pixel+1 for b in a.work.blocks)==768
        @test all(x.last_pixel+1==y.first_pixel for (x,y) in zip(a.work.blocks,a.work.blocks[2:end]))
        @test max_indexable_l_tile(a.cp,a.work.max_pixels)>=a.l_tile
        fixed=WP.choose_execution_parameters(cp,mp,3;common...,l_tile=3,sky_batch_size=2,
            chunk_capacity=96,coverage_block=32,band_rings=3,workspace_limit=0,max_pixels=17)
        @test (fixed.l_tile,fixed.sky_batch_size,fixed.chunk_capacity,fixed.band_rings,fixed.workspace_limit)==(3,2,96,3,0)
        @test fixed.feasible_candidates==1
        @test fixed.work.max_pixels==17
    end
    cp=ConvolutionParams(nside_output=8,lstart=0,lstop=64,lmax=64,numofsky=1,numofbeam=1,bnmax=4,κ=8)
    mp=automatic_scan_plan(cp;beta_order=8,precision=Float64)
    options=(;chunk_capacity=128,workspace_limit=0,verify_hits=true)
    minimum=WP.payload_estimate(cp,mp,1;l_tile=1,options...).total
    wide=WP.payload_estimate(cp,mp,1;l_tile=8,options...).total
    budget=Int((minimum+wide)÷2)
    @test_throws ArgumentError WP.plan_pixel_blocks(cp,mp;budget_bytes=budget,l_tile=8,options...)
    a=WP.choose_execution_parameters(cp,mp,1;budget_bytes=budget,nsamples=[128],chunk_capacity=128,
        coverage_block=128,workspace_limit=0,sky_batch_size=1,max_l_tile=8)
    @test a.l_tile<8 && a.work.estimated_peak_bytes<=budget
    @test length(a.work.blocks)<=768
    starts=[first(ring_pixel_range(cp,r)) for r in 1:ring_count(cp)]
    for cap in (3,17,128),bands in (1,3,8)
        planned=WP.plan_pixel_blocks(cp,mp;budget_bytes=2<<30,max_pixels=cap,band_rings=bands,options...)
        counts=WP.partition_counts(starts,768,bands,cap)
        @test counts.blocks==length(planned.blocks)
        @test counts.ring_visits==sum(b.last_ring-b.first_ring+1 for b in planned.blocks)
    end
    for option in ((;l_tile=0),(;sky_batch_size=0),(;chunk_capacity=31,coverage_block=32),
                   (;coverage_block=0),(;workspace_limit=-1),(;max_pixels=0),(;max_l_tile=0))
        @test_throws ArgumentError WP.choose_execution_parameters(cp,mp,2;budget_bytes=1<<30,nsamples=[128],option...)
    end
    @test_throws ArgumentError WP.choose_execution_parameters(cp,mp,2;budget_bytes=1,nsamples=[128])
    @test_throws ArgumentError WP.choose_execution_parameters(cp,mp,2;budget_bytes=1<<30,nsamples=Int[])
    @test_throws ArgumentError WP.choose_execution_parameters(cp,mp,2;budget_bytes=1<<30,nsamples=[0])
end

@testset "chosen work-count score matches an exhaustive small search" begin
    cp=ConvolutionParams(nside_output=8,lstart=0,lstop=16,lmax=16,numofsky=1,numofbeam=1,bnmax=2,κ=4)
    mp=automatic_scan_plan(cp;beta_order=4,precision=Float64)
    common=(;budget_bytes=768<<20,nsamples=[512,300],workspace_limit=16<<20,coverage_block=32,
            max_l_tile=4,max_sky_batch_size=2,max_chunk_capacity=128,max_band_rings=2,max_pixels=33)
    result=WP.choose_execution_parameters(cp,mp,2;common...)
    scores=Int128[]
    for tile in result.candidate_values.l_tile,batch in result.candidate_values.sky_batch_size,
        chunk in result.candidate_values.chunk_capacity,band in result.candidate_values.band_rings
        manual=WP.choose_execution_parameters(cp,mp,2;common...,l_tile=tile,sky_batch_size=batch,chunk_capacity=chunk,band_rings=band)
        blocks=manual.work.blocks;visits=sum(b.last_ring-b.first_ring+1 for b in blocks)
        # Count the documented passes directly from the returned partition.
        geometry=length(blocks)*sum(cld(n,chunk÷32*32) for n in (512,300))
        operators=length(blocks)*cld(17,tile)
        sky=visits*cld(2,batch)*cld(17,tile)
        push!(scores,geometry+operators+sky)
    end
    @test result.proxy==minimum(scores)
end
