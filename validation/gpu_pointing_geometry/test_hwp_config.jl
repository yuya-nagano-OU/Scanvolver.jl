using Scanvolver,Falcons,Test,TOML
using HDF5
ext=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
cfg=TOML.parsefile(ARGS[1]);det=cfg["detector"][1]
"Message of the ArgumentError thrown by `f`, or `nothing` if it throws none."
function argument_error(f)
    try
        f()
    catch err
        err isa ArgumentError && return err.msg
        rethrow()
    end
    nothing
end
@testset "explicit HWP configuration and frame" begin
    @test !ext.PointingHWPConfig.hwp_enabled(cfg)
    @test ext.PointingHWPConfig.observation_hwp(cfg,det)===nothing
    cfg["scan"]["hwp"]="ideal"
    cfg["hwp"]=Dict("angular_speed_radpsec"=>1.0,"start_angle_rad"=>.3)
    det["hwp_angle_offset_rad"]=-.1
    # Negative control: an enabled HWP needs one explicit phase origin shared by
    # all detectors; it must not fall back to each detector's start time.
    no_origin=deepcopy(cfg);delete!(no_origin["scan"],"start_time_simulation_s")
    message=argument_error(()->ext.GPUOnTheFly.observation(no_origin,no_origin["detector"][1]))
    @test message!==nothing && occursin("start_time_simulation_s",message)
    # Without HWP the same exact-mode fixture needs no common origin.
    no_hwp=deepcopy(no_origin);no_hwp["scan"]["hwp"]="none"
    @test ext.GPUOnTheFly.observation(no_hwp,no_hwp["detector"][1]).hwp===nothing
    nonfinite=deepcopy(cfg);nonfinite["scan"]["start_time_simulation_s"]=NaN
    message=argument_error(()->ext.GPUOnTheFly.observation(nonfinite,nonfinite["detector"][1]))
    @test message!==nothing && occursin("origin must be finite",message)
    # Normal case: the fixture states its common time origin explicitly.
    cfg["scan"]["start_time_simulation_s"]=0.0
    obs=ext.GPUOnTheFly.observation(cfg,det)
    @test obs.start_time_simulation_s==0.0
    # Detectors with later start times share the same origin.
    @test all(d->ext.GPUOnTheFly.observation(cfg,d).start_time_simulation_s==0.0,cfg["detector"])
    @test obs.hwp.start_angle_rad≈.2
    @test obs.hwp.ang_speed_radpsec==1.
    cfg["hwp"]["angular_speed_radpsec"]=Inf
    message=argument_error(()->ext.GPUOnTheFly.observation(cfg,det))
    @test message!==nothing && occursin("HWP speed and phase must be finite",message)
    @test_throws DimensionMismatch ext.PointingHWPConfig.matrix4([[1,2]])
end
