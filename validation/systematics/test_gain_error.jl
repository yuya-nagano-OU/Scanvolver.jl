include("wigner_systematics_fixture.jl")
@testset "Gain model inputs and time windows" begin
    cfg=config("none","qpair");cfg["systematics"]["gain_error"]=dynamic
    a=only(SV._on_the_fly_gain_errors(cfg))
    later=deepcopy(cfg);later["detector"][1]["start_time_s"]+=1000.
    b=only(SV._on_the_fly_gain_errors(later))
    @test SV._gain_sample_weights(a,21)==SV._gain_sample_weights(b,1)
    @test SV._gain_has_difference(a)
    @test SV._gain_sample_weights(a,1)!=SV._gain_sample_weights(a,31)
    bad=deepcopy(cfg);bad["systematics"]["gain_error"]["plus"]["offset"]=-2.
    @test_throws ArgumentError SV._on_the_fly_gain_errors(bad)
    bad=deepcopy(cfg);bad["systematics"]["gain_error"]["amplitud"]=1.
    @test_throws ArgumentError SV._on_the_fly_gain_errors(bad)
    bad=deepcopy(cfg);bad["convolution"]["detector_pair"]="none"
    @test_throws ArgumentError SV._on_the_fly_gain_errors(bad)
end
@testset "On-the-fly gain against direct Wigner TOD" begin
    for (name,hwp,mode,gain) in (("fixed_qpair","none","qpair",fixed),
        ("dynamic_single","none","none",Dict("offset"=>.01,"amplitude"=>.02,"frequency_hz"=>.00017)),
        ("dynamic_qpair_fourier","fourier","qpair",dynamic),("dynamic_upair_ideal","ideal","upair",dynamic),
        ("dynamic_upair_no_hwp","none","upair",dynamic),
        ("common_pair","none","qpair",Dict("offset"=>.003,"amplitude"=>.02,"frequency_hz"=>.02/7)))
        cfg=config(hwp,mode);cfg["systematics"]["gain_error"]=deepcopy(gain)
        if name=="dynamic_upair_ideal"
            cfg["systematics"]["pointing_error"]=Dict("dx_rad"=>.012,"sigma_x_rad"=>.002,"seed"=>42)
        end
        println("CASE ",name);flush(stdout)
        reference=direct_reference(cfg)
        target=joinpath(root,name)
        plan=plan_pointing_convolution(cfg,inputs;band_rings=3,coverage_block=16,chunk_capacity=128,l_tile=4,sky_batch_size=1,workspace_limit=64<<20,device_budget_bytes=1<<30,device=0)
        summary=convolve_pointing_to_hdf5(cfg,inputs,target;controls...)
        actual=read_pointing_hdf5(joinpath(target,"maps.h5"))
        @test summary["complete"]
        @test summary["gain_error"]["pair_difference"]==(mode!="none" && name!="common_pair")
        @test plan.metadata["gain_error"]==summary["gain_error"]
        @test sum(actual.hits)==1728
        @test sum(actual.weight_sum)==(mode=="none" ? 1728 : 3456)
        check_map(actual.map,reference)
        if name=="dynamic_qpair_fourier"
            direct=joinpath(root,"direct_full")
            convolve_pointing_to_hdf5(cfg,inputs,direct;merge(controls,(;selection=:full,workspace_limit=0))...)
            check_map(read_pointing_hdf5(joinpath(direct,"maps.h5")).map,reference)
        end
    end
end
@testset "Gain with multiple shared-beam pairs and checkpointing" begin
    cfg=config("ideal","qpair")
    cfg["systematics"]["gain_error"]=deepcopy(dynamic)
    second=deepcopy(only(cfg["detector"]))
    second["name"]="gain_check_second";second["orientation_deg"]=7.
    second["start_time_s"]+=100.;second["weight"]=.7
    second["gain_error"]=deepcopy(dynamic)
    second["gain_error"]["plus"]["offset"]=-.017
    second["gain_error"]["minus"]["offset"]=.006
    push!(cfg["detector"],second)
    reference=direct_reference(cfg)
    grouped=joinpath(root,"grouped_gain")
    plan=plan_pointing_convolution(cfg,inputs;band_rings=3,coverage_block=16,chunk_capacity=128,
        l_tile=4,sky_batch_size=1,workspace_limit=64<<20,device_budget_bytes=1<<30,device=0,group_beams=true)
    @test plan.metadata["moment_buffers"]==12
    @test plan.metadata["group_moment_buffers"]==6
    summary=convolve_pointing_to_hdf5(cfg,inputs,grouped;plan.options...,reclaim_per_band=false)
    actual=read_pointing_hdf5(joinpath(grouped,"maps.h5"))
    @test summary["complete"]
    check_map(actual.map,reference)
    individual=joinpath(root,"individual_gain")
    convolve_pointing_to_hdf5(cfg,inputs,individual;controls...,group_beams=false,detector_order=[2,1])
    check_map(read_pointing_hdf5(joinpath(individual,"maps.h5")).map,reference)
    checkpoint=joinpath(root,"resumed_gain")
    partial=convolve_pointing_to_hdf5(cfg,inputs,checkpoint;controls...,band_limit=1)
    @test !partial["complete"]
    summary=convolve_pointing_to_hdf5(cfg,inputs,checkpoint;controls...,resume=true)
    @test summary["complete"]
    check_map(read_pointing_hdf5(joinpath(checkpoint,"maps.h5")).map,reference)
    if length(CUDA.devices())>=2
        merged=joinpath(root,"parallel_gain")
        summary=convolve_pointing_to_hdf5(cfg,inputs,merged;controls...,devices=[0,1])
        @test summary["complete"]
        @test summary["gain_error"]["pair_difference"]
        check_map(read_pointing_hdf5(joinpath(merged,"maps.h5")).map,reference)
    end
    float32=deepcopy(cfg);float32["convolution"]["precision"]="Float32"
    output=joinpath(root,"float32_gain")
    summary=convolve_pointing_to_hdf5(float32,inputs,output;controls...)
    @test summary["complete"]
    check_map(read_pointing_hdf5(joinpath(output,"maps.h5")).map,reference;atol=3e-5)
end

@testset "Gain-weighted constant moment against analytic sample sum" begin
    cfg=config("none","qpair")
    cfg["systematics"]["gain_error"]=Dict("plus"=>Dict("offset"=>.013),
        "minus"=>Dict("offset"=>-.009),"amplitude"=>.001,"frequency_hz"=>.02/7)
    obs=OnTheFly.observation(cfg,only(cfg["detector"]))
    ext=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
    adapter=ext.FalconsDeviceAdapter
    geometry=ext.GPUPointingGeometry
    moments=ext.GPURawMoments
    grid=geometry.PixelGrid(2)
    device_plan=adapter.DevicePlan(obs;max_chunk_samples=128)
    cp=ConvolutionParams(nside_output=2,lmax=LMAX,lstop=LMAX,bnmax=LMAX,κ=2LMAX)
    mp=SV._pointing_scan_plan(cp,0.;beta_order=16,precision=Float64)
    state=moments.RawMomentState(mp,1:48)
    diff_state=moments.RawMomentState(mp,1:48)
    model=only(SV._on_the_fly_gain_errors(cfg))
    cpu=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
    p=cpu isa Tuple ? first(cpu) : cpu
    t=Falcons.get_times(obs).-cfg["scan"]["start_time_simulation_s"]
    expected_mean=zeros(48);expected_diff=zeros(48)
    try
        for first_sample in 1:128:obs.n_samples
            ids=first_sample:min(first_sample+127,obs.n_samples)
            chunk=geometry.geometry_chunk(device_plan,grid,ids;gain_error=model,gain_delta=true)
            try
                moments.add_chunk!(state,chunk;signal_gain=chunk.gain_mean,workspace_limit=64<<20)
                moments.add_chunk!(diff_state,chunk;signal_gain=chunk.gain_diff,workspace_limit=64<<20)
            finally
                geometry.free_chunk!(chunk)
            end
            for i in ids
                pixel=SV.ang2pixRing(cp.resol,p[1,i],p[2,i])
                expected_mean[pixel]+=.002+.001sin(2pi*(.02/7)*t[i])
                expected_diff[pixel]+=.011
            end
        end
        @test sum(Array(state.hits))==obs.n_samples
        @test Array(state.sums[1,1,mp.kappa+1,mp.nmax+1,:])≈expected_mean atol=2e-13
        @test Array(diff_state.sums[1,1,mp.kappa+1,mp.nmax+1,:])≈expected_diff atol=2e-13
    finally
        moments.free!(state);moments.free!(diff_state)
        adapter.close!(device_plan);geometry.close!(grid)
    end
end

@testset "Direct gain perturbation with mixed detector group" begin
    cfg=config("none","upair")
    second=deepcopy(only(cfg["detector"]))
    second["name"]="no_gain"
    second["orientation_deg"]=7.
    second["weight"]=.7
    push!(cfg["detector"],second)
    cfg["detector"][1]["gain_error"]=Dict("plus"=>Dict("offset"=>1.2e-5),
        "minus"=>Dict("offset"=>-8e-6),"amplitude"=>2e-6,"frequency_hz"=>.02/7)
    cfg["convolution"]["gain_output"]="delta"
    reference=direct_reference(cfg)
    target=joinpath(root,"gain_delta")
    plan=plan_pointing_convolution(cfg,inputs;band_rings=3,coverage_block=16,chunk_capacity=128,
        l_tile=4,sky_batch_size=1,workspace_limit=64<<20,device_budget_bytes=1<<30,device=0)
    @test plan.metadata["gain_error"]["output"]=="delta"
    partial=convolve_pointing_to_hdf5(cfg,inputs,target;plan.options...,band_limit=1,reclaim_per_band=false)
    @test !partial["complete"]
    summary=convolve_pointing_to_hdf5(cfg,inputs,target;controls...,resume=true)
    @test summary["gain_error"]["output"]=="delta"
    data=read_pointing_hdf5(joinpath(target,"maps.h5"))
    @test sum(data.hits)==3456
    check_map(data.map,reference;atol=1e-13)
    if length(CUDA.devices())>=2
        target=joinpath(root,"gain_delta_parallel")
        summary=convolve_pointing_to_hdf5(cfg,inputs,target;controls...,devices=[0,1])
        @test summary["gain_error"]["output"]=="delta"
        check_map(read_pointing_hdf5(joinpath(target,"maps.h5")).map,reference;atol=1e-13)
    end
    float32=deepcopy(cfg);float32["convolution"]["precision"]="Float32"
    target=joinpath(root,"gain_delta_float32")
    convolve_pointing_to_hdf5(float32,inputs,target;controls...)
    delta=read_pointing_hdf5(joinpath(target,"maps.h5")).map
    check_map(delta,reference;atol=1e-9)
    delete!(float32["convolution"],"gain_output")
    target=joinpath(root,"gain_float32_signal")
    convolve_pointing_to_hdf5(float32,inputs,target;controls...)
    signal=read_pointing_hdf5(joinpath(target,"maps.h5")).map
    delete!(float32["detector"][1],"gain_error")
    target=joinpath(root,"gain_float32_nominal")
    convolve_pointing_to_hdf5(float32,inputs,target;controls...)
    nominal=read_pointing_hdf5(joinpath(target,"maps.h5")).map
    mask=isfinite.(reference)
    direct_error=norm(delta[mask]-reference[mask])
    subtraction_error=norm((signal-nominal)[mask]-reference[mask])
    @test direct_error<subtraction_error
    println("Float32 gain delta direct RMS error ",direct_error/sqrt(count(mask)),
        ", subtraction RMS error ",subtraction_error/sqrt(count(mask)))
    for (name,gain) in (("common_delta",Dict("offset"=>1e-6)),("zero_delta",Dict()))
        simple=config("none","qpair");simple["convolution"]["gain_output"]="delta"
        simple["systematics"]["gain_error"]=gain
        expected=direct_reference(simple)
        target=joinpath(root,name)
        summary=convolve_pointing_to_hdf5(simple,inputs,target;controls...)
        @test !summary["gain_error"]["pair_difference"]
        check_map(read_pointing_hdf5(joinpath(target,"maps.h5")).map,expected;atol=1e-13)
    end
end

@testset "Gain delta with Fourier HWP and pointing jitter" begin
    cfg=config("fourier","upair")
    cfg["systematics"]["gain_error"]=deepcopy(dynamic)
    cfg["systematics"]["pointing_error"]=Dict("dx_rad"=>.012,"sigma_x_rad"=>.002,"seed"=>42)
    cfg["convolution"]["gain_output"]="delta"
    reference=direct_reference(cfg)
    target=joinpath(root,"delta_fourier_jitter")
    summary=convolve_pointing_to_hdf5(cfg,inputs,target;controls...)
    @test summary["complete"]
    @test summary["gain_error"]["output"]=="delta"
    @test summary["pointing_science"]["beta_max"]>=summary["pointing_science"]["observed_beta_max"]
    check_map(read_pointing_hdf5(joinpath(target,"maps.h5")).map,reference;atol=1e-12)
end

@testset "Common numerical pointing plan" begin
    cfg=config("none","none")
    cfg["convolution"]["kappa"]="auto"
    cfg["convolution"]["beta_order"]="auto"
    nominal_ref=direct_reference(cfg)
    perturbed=deepcopy(cfg)
    perturbed["systematics"]["pointing_error"]=Dict("dx_rad"=>.001,"dy_rad"=>-.002)
    perturbed_ref=direct_reference(perturbed)
    expected=perturbed_ref-nominal_ref
    for atol in (1e-5,1e-8,1e-10)
        cfg["convolution"]["pointing_wigner_atol"]=atol
        perturbed["convolution"]["pointing_wigner_atol"]=atol
        id=string(atol)
        pert_path=joinpath(root,"pointing_pert_"*id)
        p=convolve_pointing_to_hdf5(perturbed,inputs,pert_path;controls...)
        actual=read_pointing_hdf5(joinpath(pert_path,"maps.h5")).map
        independent_path=joinpath(root,"pointing_independent_"*id)
        convolve_pointing_to_hdf5(cfg,inputs,independent_path;controls...)
        independent=actual-read_pointing_hdf5(joinpath(independent_path,"maps.h5")).map
        shared=deepcopy(cfg);shared["convolution"]["pointing_reference_plan"]=pert_path
        common_path=joinpath(root,"pointing_common_"*id)
        plan=plan_pointing_convolution(shared,inputs;device_budget_bytes=1<<30,device=0)
        @test plan.metadata["pointing_science"]["reference_run_fingerprint"]==p["run_fingerprint"]
        partial=convolve_pointing_to_hdf5(shared,inputs,common_path;plan.options...,band_limit=1,reclaim_per_band=false)
        @test !partial["complete"]
        resume=plan_pointing_convolution(shared,inputs;resume_from=common_path,device_budget_bytes=1<<30,device=0)
        q=convolve_pointing_to_hdf5(shared,inputs,common_path;resume.options...,reclaim_per_band=false)
        @test q["complete"]
        @test all(q[key]==p[key] for key in ("beta_max","kappa","beta_order","planned_blocks"))
        common=actual-read_pointing_hdf5(joinpath(common_path,"maps.h5")).map
        mask=isfinite.(expected)
        independent_error=norm(independent[mask]-expected[mask])/norm(expected[mask])
        common_error=norm(common[mask]-expected[mask])/norm(expected[mask])
        @test isfinite(common_error)
        if atol==1e-10
            @test common_error<1e-6
            if length(CUDA.devices())>=2
                parallel_plan=plan_pointing_convolution(shared,inputs;device_budget_bytes=1<<30,devices=[0,1])
                target=joinpath(root,"pointing_common_parallel")
                parallel=convolve_pointing_to_hdf5(shared,inputs,target;parallel_plan.options...)
                @test parallel["pointing_science"]==q["pointing_science"]
                check_map(read_pointing_hdf5(joinpath(target,"maps.h5")).map,
                    read_pointing_hdf5(joinpath(common_path,"maps.h5")).map;atol=1e-11)
            end
            invalid=deepcopy(shared);invalid["convolution"]["precision"]="Float32"
            @test_throws ArgumentError plan_pointing_convolution(invalid,inputs)
        end
        println("Pointing atol ",atol," independent relative error ",independent_error,
            ", shared relative error ",common_error)
    end
end

# A full-sky year with a constant sky and axisymmetric beam removes subpixel
# effects from SBM's fixed gain field; use the identical actual scan angles.
@testset "SBM fixed differential gain fixture" begin
    sky=zeros(ComplexF64,3,NCOEFF);beam=copy(sky)
    sky[1,1]=sqrt(4pi);beam[1,1]=inv(sqrt(4pi))
    sdir=joinpath(root,"sbm_inputs");write_inputs(sdir,sky,beam)
    cfg=config("none","qpair");cfg["scan"]["mode"]="exact";cfg["scan"]["sampling_rate_hz"]=.002
    cfg["harmonics"]["nside"]=4
    cfg["detector"][1]["duration_s"]=365.25*86400
    cfg["systematics"]["gain_error"]=fixed
    obs=OnTheFly.observation(cfg,only(cfg["detector"]))
    result=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
    p=result isa Tuple ? first(result) : result
    cp=ConvolutionParams(nside_output=4,lmax=LMAX,lstop=LMAX)
    pix=[SV.ang2pixRing(cp.resol,p[1,i],p[2,i]) for i in axes(p,2)]
    h5open(joinpath(root,"sbm_gain_angles.h5"),"w") do f
        f["pixel"]=pix;f["psi"]=p[3,:];HDF5.attributes(f)["nside"]=4
        HDF5.attributes(f)["gain_plus"]=.013;HDF5.attributes(f)["gain_minus"]=-.009
    end
    settings=merge(controls,(;chunk_capacity=8192,coverage_block=128,band_rings=8))
    for (name,error) in (("sbm_gain",fixed),("sbm_nominal",Dict()))
        cfg["systematics"]["gain_error"]=error
        summary=convolve_pointing_to_hdf5(cfg,sdir,joinpath(root,name);settings...)
        @test summary["complete"]
    end
end
