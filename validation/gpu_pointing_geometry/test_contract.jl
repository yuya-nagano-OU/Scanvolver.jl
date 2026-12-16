using CUDA,Falcons,Scanvolver,HDF5,TOML,Test
include("falcons_adapter.jl");include("gpu_geometry.jl");include("gpu_moments.jl");include("gpu_blocks.jl");include("on_the_fly.jl")
using .GPUOnTheFly
cfg=TOML.parsefile(ARGS[1]);output=ARGS[2]
@testset "explicit validated scope and caller device on errors" begin
    for (section,key,value) in (("scan","mode","unknown"),("scan","hwp","rotating"),
                               ("scan","output_coordinates","Galactic"),("harmonics","coordinates","Galactic"))
        bad=deepcopy(cfg);bad[section][key]=value
        @test_throws ArgumentError observation(bad,bad["detector"][1])
    end
    bad=deepcopy(cfg);bad["detector"][1]["pol_angle_rad"]=0.1
    @test_throws ArgumentError observation(bad,bad["detector"][1])
    CUDA.device!(1)
    for (i,key,value) in ((1,"precision","Float16"),(2,"rcond",NaN))
        bad=deepcopy(cfg);bad["convolution"][key]=value
        @test_throws ArgumentError convolve_case(bad,"unused",joinpath(output,"case_$i");device=0)
        @test CUDA.device()==CUDA.CuDevice(1)
    end
end
