using Scanvolver,Falcons,Test
include("pixel_blocks.jl")
using .GPUWorkPlanning
@testset "precision-specific payload units" begin
    cp=ConvolutionParams(nside_output=512,lstart=0,lstop=1024,lmax=1024,numofsky=2,numofbeam=1,bnmax=16,κ=8)
    mp=automatic_scan_plan(cp;beta_order=8,precision=Float64)
    a=payload_estimate(cp,mp,73;precision=Float64)
    b=payload_estimate(cp,mp,73;precision=Float32)
    @test a.total isa Int128
    @test b.total isa Int128
    @test b.moments*2==a.moments
    @test b.operator*2==a.operator
    @test b.tile_arrays*2==a.tile_arrays
    @test 0<b.fixed<a.fixed<8<<30
    @test_throws ArgumentError payload_estimate(cp,mp,73;precision=Float16)
    p64=plan_pixel_blocks(cp,mp;budget_bytes=8<<30,precision=Float64)
    p32=plan_pixel_blocks(cp,mp;budget_bytes=8<<30,precision=Float32)
    @test p32.max_pixels>p64.max_pixels
    @test p32.estimated_peak_bytes<=8<<30
    @test p64.estimated_peak_bytes<=8<<30
end
