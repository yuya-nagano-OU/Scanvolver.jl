include("wigner_systematics_fixture.jl")

@testset "Fixed polarization angle against direct arbitrary-beam Wigner TOD" begin
    for (name,hwp,mode) in (("single","none","none"),("qpair","none","qpair"),
            ("upair","none","upair"),("ideal","ideal","qpair"),("fourier","fourier","upair"))
        cfg=config(hwp,mode)
        nominal=joinpath(root,name*"_nominal")
        convolve_pointing_to_hdf5(cfg,inputs,nominal;controls...)
        baseline=read_pointing_hdf5(joinpath(nominal,"maps.h5"))
        cfg["systematics"]["polarization_angle_error"]=Dict("angle_rad"=>.017)
        if name=="fourier"
            cfg["systematics"]["gain_error"]=dynamic
            cfg["systematics"]["pointing_error"]=Dict("dx_rad"=>.012,"sigma_x_rad"=>.002,"seed"=>42)
            # Match the same pointing and gain for the baseline used to subtract.
            base_config=deepcopy(cfg)
            delete!(base_config["systematics"],"polarization_angle_error")
            nominal=joinpath(root,name*"_other_systematics")
            convolve_pointing_to_hdf5(base_config,inputs,nominal;controls...)
            baseline=read_pointing_hdf5(joinpath(nominal,"maps.h5"))
        end
        signal=joinpath(root,name*"_signal")
        summary=convolve_pointing_to_hdf5(cfg,inputs,signal;controls...)
        @test summary["polarization_angle_error"]["angle_rad"]==[.017]
        actual=read_pointing_hdf5(joinpath(signal,"maps.h5"))
        check_map(actual.map,direct_reference(cfg);atol=1e-11)
        cfg["convolution"]["polarization_angle_output"]="delta"
        delta=joinpath(root,name*"_delta")
        summary=convolve_pointing_to_hdf5(cfg,inputs,delta;controls...)
        @test summary["polarization_angle_error"]["output"]=="delta"
        difference=read_pointing_hdf5(joinpath(delta,"maps.h5"))
        check_map(difference.map,direct_reference(cfg);atol=1e-12)
        check_map(difference.map,actual.map-baseline.map;atol=1e-12)
        @test difference.hits==baseline.hits
        @test difference.weight_sum==baseline.weight_sum
        @test difference.h2≈baseline.h2 atol=1e-13 nans=true
        @test difference.h4≈baseline.h4 atol=1e-13 nans=true
        println("CASE ",name," completed");flush(stdout)
    end
end

@testset "Angle-aware beam grouping, checkpoint and workers" begin
    cfg=config("ideal","qpair")
    cfg["systematics"]["polarization_angle_error"]=Dict("angle_rad"=>.01)
    second=deepcopy(only(cfg["detector"]))
    second["name"]="same_angle";second["orientation_deg"]=7.;second["weight"]=.7
    third=deepcopy(second);third["name"]="different_angle"
    third["polarization_angle_error"]=Dict("angle_rad"=>-.02)
    third["start_time_s"]+=200.;third["weight"]=.8
    append!(cfg["detector"],[second,third])
    cfg["convolution"]["polarization_angle_output"]="delta"
    reference=direct_reference(cfg)
    plan=plan_pointing_convolution(cfg,inputs;band_rings=3,coverage_block=16,
        chunk_capacity=128,l_tile=4,sky_batch_size=1,workspace_limit=64<<20,device_budget_bytes=1<<30)
    @test plan.metadata["groups"]==[[1,2],[3]]
    @test plan.metadata["polarization_angle_error"]["angle_rad"]==[.01,.01,-.02]
    target=joinpath(root,"angle_group")
    partial=convolve_pointing_to_hdf5(cfg,inputs,target;plan.options...,band_limit=1)
    @test !partial["complete"]
    resumed=plan_pointing_convolution(cfg,inputs;resume_from=target,device_budget_bytes=1<<30)
    summary=convolve_pointing_to_hdf5(cfg,inputs,target;resumed.options...)
    @test summary["complete"]
    check_map(read_pointing_hdf5(joinpath(target,"maps.h5")).map,reference;atol=1e-12)
    if length(CUDA.devices())>=2
        target=joinpath(root,"angle_parallel")
        summary=convolve_pointing_to_hdf5(cfg,inputs,target;controls...,devices=[0,1])
        @test summary["polarization_angle_error"]["angle_rad"]==[.01,.01,-.02]
        check_map(read_pointing_hdf5(joinpath(target,"maps.h5")).map,reference;atol=1e-12)
    end
end

@testset "Tiny Float32 angle delta and zero HWP beam" begin
    cfg=config("ideal","none")
    cfg["convolution"]["polarization_angle_output"]="delta"
    cfg["systematics"]["polarization_angle_error"]=Dict("angle_rad"=>0.)
    target=joinpath(root,"zero_delta")
    summary=convolve_pointing_to_hdf5(cfg,inputs,target;controls...)
    zero=read_pointing_hdf5(joinpath(target,"maps.h5"))
    @test any(isfinite,zero.map)
    @test all(iszero,zero.map[isfinite.(zero.map)])
    cfg["systematics"]["polarization_angle_error"]["angle_rad"]=1e-7
    reference=direct_reference(cfg)
    cfg["convolution"]["precision"]="Float32"
    target=joinpath(root,"tiny_delta")
    convolve_pointing_to_hdf5(cfg,inputs,target;controls...)
    actual=read_pointing_hdf5(joinpath(target,"maps.h5")).map
    check_map(actual,reference;atol=1e-11)
    delete!(cfg["convolution"],"polarization_angle_output")
    target=joinpath(root,"tiny_signal")
    convolve_pointing_to_hdf5(cfg,inputs,target;controls...)
    signal=read_pointing_hdf5(joinpath(target,"maps.h5")).map
    delete!(cfg["systematics"],"polarization_angle_error")
    target=joinpath(root,"tiny_nominal")
    convolve_pointing_to_hdf5(cfg,inputs,target;controls...)
    nominal=read_pointing_hdf5(joinpath(target,"maps.h5")).map
    mask=isfinite.(reference)
    direct_error=norm(actual[mask]-reference[mask])/norm(reference[mask])
    subtraction_error=norm((signal-nominal)[mask]-reference[mask])/norm(reference[mask])
    @test direct_error<subtraction_error
    println("Float32 angle delta relative error ",direct_error," vs subtraction ",subtraction_error)
end
