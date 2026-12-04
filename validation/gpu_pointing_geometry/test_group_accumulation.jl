using Scanvolver,Falcons,CUDA,Test
const EX=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
const GF=EX.GPUOnTheFly
const WP=EX.GPUWorkPlanning
CUDA.device!(0);CUDA.allowscalar(false)

@testset "weighted group cancellation survives thousands of Float32 additions" begin
    states=[(sums=CUDA.zeros(ComplexF32,2,1,1,1,2),) for _ in 1:2]
    wide=[CUDA.zeros(ComplexF64,size(s.sums)) for s in states]
    old=[CUDA.zeros(ComplexF32,size(s.sums)) for s in states]
    try
        # The true weighted residual is 512; a sequential Float32 sum loses it.
        for (x,w) in [(Float32(2^24),1.0);fill((1f0,0.25),2048);(-Float32(2^24),1.0)]
            fill!(states[1].sums,ComplexF32(x,-x))
            fill!(states[2].sums,ComplexF32(-x,x))
            GF.add_group_moments!(wide,states,w)
            for (a,s) in zip(old,states);a .+= w.*s.sums;end
        end
        CUDA.synchronize()
        @test all(==(512-512im),Array(wide[1]))
        @test all(==(-512+512im),Array(wide[2]))
        @test all(iszero,Array(old[1]))
        raw=GF.operator_group_moments!(states,wide)
        @test all(eltype(a)===ComplexF32 for a in raw)
        @test all(a===s.sums for (a,s) in zip(raw,states))
        @test all(==(ComplexF32(512,-512)),Array(raw[1]))
        @test all(==(ComplexF32(-512,512)),Array(raw[2]))
        @test all(GF.operator_group_moments!(states,CuArray[])[i]===states[i].sums for i in 1:2)
    finally
        CUDA.synchronize()
        foreach(CUDA.unsafe_free!,wide);foreach(CUDA.unsafe_free!,old)
        foreach(s->CUDA.unsafe_free!(s.sums),states)
    end
    states64=[(sums=CUDA.zeros(ComplexF64,2,1,1,1,2),)]
    wide64=[CUDA.ones(ComplexF64,size(first(states64).sums))]
    try
        @test GF.operator_group_moments!(states64,wide64)===wide64
    finally
        foreach(CUDA.unsafe_free!,wide64);foreach(s->CUDA.unsafe_free!(s.sums),states64)
    end
end

@testset "group buffer bytes constrain production pixel blocks" begin
    cp=ConvolutionParams(nside_output=512,lstart=0,lstop=1024,lmax=1024,numofsky=2,numofbeam=1,bnmax=34,κ=16)
    mp=automatic_scan_plan(cp;beta_order=16,precision=Float32)
    old=WP.payload_estimate(cp,mp,73;precision=Float32,hwp=true,moment_buffers=10)
    new=WP.payload_estimate(cp,mp,73;precision=Float32,hwp=true,moment_buffers=10,group_moment_buffers=5)
    @test new.moments*2==old.moments*3
    @test new.total-old.total==new.moments-old.moments
    f64=WP.payload_estimate(cp,mp,73;precision=Float64,hwp=true,moment_buffers=10)
    f64group=WP.payload_estimate(cp,mp,73;precision=Float64,hwp=true,moment_buffers=10,group_moment_buffers=5)
    @test f64.total==f64group.total
    budget=8<<30
    a=WP.plan_pixel_blocks(cp,mp;budget_bytes=budget,precision=Float32,hwp=true,moment_buffers=10)
    b=WP.plan_pixel_blocks(cp,mp;budget_bytes=budget,precision=Float32,hwp=true,moment_buffers=10,group_moment_buffers=5)
    @test b.max_pixels<a.max_pixels
    @test b.estimated_peak_bytes<=budget
    @test first(b.blocks).first_pixel==1 && last(b.blocks).last_pixel==12*512^2
    @test all(x.last_pixel+1==y.first_pixel for (x,y) in zip(b.blocks,b.blocks[2:end]))
    @test_throws ArgumentError WP.payload_estimate(cp,mp,1;moment_buffers=2,group_moment_buffers=3)
    @test_throws ArgumentError WP.payload_estimate(cp,mp,1;group_moment_buffers=-1)
end
