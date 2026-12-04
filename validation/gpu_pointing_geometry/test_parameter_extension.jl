using Scanvolver,Test
@testset "planner remains optional before Falcons loads" begin
    @test isdefined(Scanvolver,:plan_pointing_convolution)
    @test isempty(methods(plan_pointing_convolution))
end
using Falcons
@testset "Falcons activates the public planning API" begin
    @test Base.get_extension(Scanvolver,:ScanvolverFalconsExt)!==nothing
    @test length(methods(plan_pointing_convolution))==1
    @test hasmethod(plan_pointing_convolution,Tuple{Dict{String,Any},String})
end
