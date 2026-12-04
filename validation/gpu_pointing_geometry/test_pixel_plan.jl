using Scanvolver,Test,TOML
include("pixel_blocks.jl")
using .GPUWorkPlanning
@testset "closed memory plan and exact pixel partitions" begin
    cp=ConvolutionParams(nside_output=32,lstart=0,lstop=64,lmax=64,numofsky=2,numofbeam=1,bnmax=4,κ=8)
    mp=automatic_scan_plan(cp;beta_order=8,precision=Float64)
    for cap in (1,73,128,511,12288)
        p=plan_pixel_blocks(cp,mp;band_rings=16,max_pixels=cap,budget_bytes=4<<30)
        @test all(b.last_pixel-b.first_pixel+1<=cap for b in p.blocks)
        @test p.estimated_peak_bytes<=p.budget_bytes
        @test first(p.blocks).first_pixel==1
        @test last(p.blocks).last_pixel==12288
        @test sum(b.last_pixel-b.first_pixel+1 for b in p.blocks)==12288
        @test all(p.blocks[i].last_pixel+1==p.blocks[i+1].first_pixel for i in 1:length(p.blocks)-1)
        for b in p.blocks
            firstp,_=ring_pixel_range(cp,b.first_ring);_,lastp=ring_pixel_range(cp,b.last_ring)
            @test firstp<=b.first_pixel<=b.last_pixel<=lastp
        end
    end
    @test_throws ArgumentError plan_pixel_blocks(cp,mp;budget_bytes=1)
    large=ConvolutionParams(nside_output=512,lstart=0,lstop=3000,lmax=3000,numofsky=2,numofbeam=1,bnmax=150,κ=8)
    large_mp=automatic_scan_plan(large;beta_order=8,precision=Float64)
    @test_throws ArgumentError plan_pixel_blocks(large,large_mp;budget_bytes=24<<30)
    centered=ConvolutionParams(nside_output=512,lstart=0,lstop=3000,lmax=3000,numofsky=2,numofbeam=1,bnmax=16,κ=8)
    centered_mp=automatic_scan_plan(centered;beta_order=8,precision=Float64)
    planned=plan_pixel_blocks(centered,centered_mp;band_rings=16,budget_bytes=32<<30)
    @test planned.max_pixels<4*512*16
    @test planned.estimated_peak_bytes<=32<<30
    println("High-l modeled cap (not a runtime measurement): ",planned.max_pixels," pixels, ",planned.estimated_peak_bytes," bytes")
end
