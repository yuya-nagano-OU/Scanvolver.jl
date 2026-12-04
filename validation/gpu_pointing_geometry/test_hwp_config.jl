using Scanvolver,Falcons,Test,TOML
using HDF5
ext=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
cfg=TOML.parsefile(ARGS[1]);det=cfg["detector"][1]
@testset "explicit HWP configuration and frame" begin
    @test !ext.PointingHWPConfig.hwp_enabled(cfg)
    @test ext.PointingHWPConfig.observation_hwp(cfg,det)===nothing
    cfg["scan"]["hwp"]="ideal"
    cfg["hwp"]=Dict("angular_speed_radpsec"=>1.0,"start_angle_rad"=>.3)
    det["hwp_angle_offset_rad"]=-.1
    obs=ext.GPUOnTheFly.observation(cfg,det)
    @test obs.start_time_simulation_s==0.0
    @test obs.hwp.start_angle_rad≈.2
    @test obs.hwp.ang_speed_radpsec==1.
    cfg["hwp"]["angular_speed_radpsec"]=Inf
    @test_throws ArgumentError ext.GPUOnTheFly.observation(cfg,det)
    @test_throws DimensionMismatch ext.PointingHWPConfig.matrix4([[1,2]])
end
