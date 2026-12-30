# convolution.method = "local_signal" against the operator method and against the
# direct Wigner sum of the fixture. Usage: test_local_signal.jl NEW_OUTPUT_DIRECTORY
include("wigner_systematics_fixture.jl")
const EXT=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
const jitter=Dict{String,Any}("dx_rad"=>.012,"dy_rad"=>-.004,"sigma_x_rad"=>.006,"sigma_y_rad"=>.004)
skies=[harmonics(x) for x in (.2,1.1,2.3)]
three=joinpath(root,"three_skies");mkpath(three)
h5open(joinpath(three,"sky_alm.h5"),"w") do f
    f["alm_teb"]=cat((permutedims(sky) for sky in skies)...;dims=3)
    HDF5.attributes(f)["coordinates"]="Ecliptic"
end
cp(joinpath(inputs,"beam_alm.h5"),joinpath(three,"beam_alm.h5"))

# The same inputs with a second, different beam.
two_beams=joinpath(root,"two_beams");mkpath(two_beams)
cp(joinpath(inputs,"sky_alm.h5"),joinpath(two_beams,"sky_alm.h5"))
h5open(joinpath(two_beams,"beam_alm.h5"),"w") do f
    f["blm_teb"]=cat(permutedims(raw_beam),permutedims(harmonics(1.7));dims=3)
end

function local_config(hwp;error=jitter,pair="none",seeds...)
    cfg=config(hwp,pair)
    cfg["convolution"]["method"]="local_signal"
    cfg["systematics"]["pointing_error"]=merge(error,Dict{String,Any}(String(k)=>v for (k,v) in seeds))
    cfg
end
function with_method(cfg,method;seed=nothing)
    cfg=deepcopy(cfg);cfg["convolution"]["method"]=method
    if seed!==nothing
        delete!(cfg["systematics"]["pointing_error"],"seeds");cfg["systematics"]["pointing_error"]["seed"]=seed
    end
    cfg
end
function run_case(cfg,name;input=inputs,options...)
    target=joinpath(root,name)
    summary=convolve_pointing_to_hdf5(cfg,input,target;merge(controls,values(options))...)
    summary,read_pointing_hdf5(joinpath(target,"maps.h5"))
end
function reference_map(cfg,sky)
    global raw_sky=sky
    direct_reference(cfg)[:,:,1]
end
function same_scan(a,b)
    @test a.hits==b.hits
    # Weights that are not powers of two round differently in another order.
    @test a.weight_sum≈b.weight_sum rtol=4eps()
    for field in (:h2,:h4,:inverse_condition,:detector_psi2_sum,:detector_psi4_sum)
        @test getfield(a,field)≈getfield(b,field) atol=1e-10
    end
end
function same_run(a,b;atol=3e-11)
    same_scan(a,b)
    @test a.weighted_rhs≈b.weighted_rhs atol=atol*maximum(a.hits)
    check_map(a.map,b.map;atol)
end

@testset "Same maps as the operator method and the direct sum" begin
    gain=Dict("offset"=>.01,"amplitude"=>.02,"frequency_hz"=>.00017)
    angle=Dict("angle_rad"=>.03)
    for (name,hwp,change!) in (
        ("no_hwp","none",cfg->nothing),
        ("ideal","ideal",cfg->nothing),
        ("fourier","fourier",cfg->nothing),
        ("weight","none",cfg->only(cfg["detector"])["weight"]=.7),
        ("nominal","ideal",cfg->delete!(cfg["systematics"],"pointing_error")),
        ("gain","none",cfg->cfg["systematics"]["gain_error"]=gain),
        ("gain_delta","fourier",cfg->(cfg["systematics"]["gain_error"]=gain;cfg["convolution"]["gain_output"]="delta")),
        ("angle","ideal",cfg->cfg["systematics"]["polarization_angle_error"]=angle),
        ("angle_delta","none",cfg->(cfg["systematics"]["polarization_angle_error"]=angle;
                                    cfg["convolution"]["polarization_angle_output"]="delta")))
        println("CASE ",name);flush(stdout)
        cfg=local_config(hwp;seed=42);change!(cfg)
        summary,actual=run_case(cfg,name)
        @test summary["complete"] && summary["convolution_method"]=="local_signal"
        @test summary["num_maps"]==summary["num_skies"]==1
        @test sum(actual.hits)==1728
        @test summary["counts"]["operator_builds"]==summary["counts"]["moment_states"]==0
        _,expected=run_case(with_method(cfg,"operator"),name*"_operator")
        same_run(actual,expected)
        check_map(actual.map,reshape(reference_map(cfg,skies[1]),48,3,1))
    end
end

"Add a detector with another trajectory, weight and name; `settings` override it."
function add_detector!(cfg,name;settings...)
    detector=deepcopy(first(cfg["detector"]))
    merge!(detector,Dict("name"=>name,"orientation_deg"=>71.,"focal_theta_deg"=>3.,"weight"=>.6,"start_time_s"=>1700.),
           Dict{String,Any}(String(k)=>v for (k,v) in settings))
    push!(cfg["detector"],detector)
    cfg
end

@testset "Detector pairs and several detectors" begin
    gain=Dict{String,Any}("offset"=>.001,"amplitude"=>.005,"frequency_hz"=>.00017,
        "plus"=>Dict("offset"=>.012),"minus"=>Dict("offset"=>-.011,"phase_rad"=>2.1))
    own_error=Dict{String,Any}("dx_rad"=>-.003,"sigma_x_rad"=>0.,"sigma_y_rad"=>0.)
    for (name,hwp,pair,beams,change!) in (
        ("qpair","none","qpair",1,cfg->nothing),
        ("upair","none","upair",1,cfg->nothing),
        ("qpair_ideal_gain","ideal","qpair",1,cfg->cfg["systematics"]["gain_error"]=gain),
        ("upair_fourier_gain","fourier","upair",1,cfg->cfg["systematics"]["gain_error"]=gain),
        ("upair_ideal_gain_delta","ideal","upair",1,
            cfg->(cfg["systematics"]["gain_error"]=gain;cfg["convolution"]["gain_output"]="delta")),
        ("two_detectors","none","none",1,cfg->add_detector!(cfg,"b")),
        ("three_detectors","ideal","none",1,cfg->(add_detector!(cfg,"b";pointing_error=own_error);
            add_detector!(cfg,"c";orientation_deg=40.,gain_error=Dict("offset"=>.02)))),
        ("two_angles","fourier","none",2,
            cfg->add_detector!(cfg,"b";polarization_angle_error=Dict("angle_rad"=>.05))),
        ("two_pairs","fourier","upair",1,cfg->(add_detector!(cfg,"b";gain_error=gain))),
        ("two_pairs_two_angles","ideal","qpair",2,
            cfg->add_detector!(cfg,"b";polarization_angle_error=Dict("angle_rad"=>-.04),gain_error=gain)))
        println("CASE ",name);flush(stdout)
        cfg=local_config(hwp;pair,seed=42);change!(cfg);detectors=length(cfg["detector"])
        summary,actual=run_case(cfg,name)
        @test summary["complete"] && summary["convolution_method"]=="local_signal"
        @test vec(sum(actual.hits;dims=1))==fill(1728,detectors)
        # Detectors with one beam share its expansion.
        @test summary["counts"]["local_signal_builds"]==7beams
        _,expected=run_case(with_method(cfg,"operator"),name*"_operator")
        same_run(actual,expected)
        check_map(actual.map,reshape(reference_map(cfg,skies[1]),48,3,1))
    end
    # Different beam files, in the given detector order and without grouping.
    cfg=local_config("ideal";seed=42);add_detector!(cfg,"b";beam_index=2);add_detector!(cfg,"c";orientation_deg=40.)
    _,expected=run_case(with_method(cfg,"operator"),"beams_operator";input=two_beams)
    for (name,builds,options) in (("beams",14,(;)),("beams_order",14,(;detector_order=[2,3,1])),
                                  ("beams_ungrouped",21,(;group_beams=false)))
        summary,actual=run_case(cfg,name;input=two_beams,options...)
        @test summary["counts"]["local_signal_builds"]==builds
        same_run(actual,expected)
    end
end

@testset "Seeds with detector pairs and several detectors" begin
    for (name,pair,hwp) in (("detectors","none","ideal"),("pairs","qpair","none"))
        cfg=local_config(hwp;pair,seeds=[7,8,9]);add_detector!(cfg,"b")
        _,paired=run_case(cfg,"seeds_"*name;input=three,sky_batch_size=2)
        _,broadcast=run_case(cfg,"seeds_one_sky_"*name)
        for (i,seed) in enumerate((7,8,9))
            single=with_method(cfg,"operator";seed)
            check_map(paired.map[:,:,i],reference_map(single,skies[i]))
            check_map(broadcast.map[:,:,i],reference_map(single,skies[1]))
        end
        target=joinpath(root,"seeds_resumed_"*name)
        @test !convolve_pointing_to_hdf5(cfg,inputs,target;controls...,band_limit=1)["complete"]
        @test convolve_pointing_to_hdf5(cfg,inputs,target;controls...,resume=true)["complete"]
        same_run(read_pointing_hdf5(joinpath(target,"maps.h5")),broadcast)
        if length(CUDA.devices())>=2
            plan=plan_pointing_convolution(cfg,inputs;device_budget_bytes=1<<30,devices=[0,1],band_rings=2)
            target=joinpath(root,"seeds_parallel_"*name)
            @test convolve_pointing_to_hdf5(cfg,inputs,target;plan.options...)["complete"]
            same_run(read_pointing_hdf5(joinpath(target,"maps.h5")),broadcast)
        end
        single_precision=deepcopy(cfg);single_precision["convolution"]["precision"]="Float32"
        _,actual=run_case(single_precision,"seeds_float32_"*name)
        check_map(actual.map,broadcast.map;atol=1e-5)
    end
end

@testset "Zero response" begin
    cfg=local_config("none";seed=1);cfg["convolution"]["polarization_angle_output"]="delta"
    _,actual=run_case(cfg,"zero")
    @test any(isfinite,actual.map) && all(iszero,filter(isfinite,actual.map))
end

@testset "One seed per sky" begin
    cfg=local_config("ideal";seeds=[7,8,9])
    for batch in (1,2)
        summary,actual=run_case(cfg,"paired_$batch";input=three,sky_batch_size=batch)
        @test summary["complete"] && summary["num_maps"]==summary["num_skies"]==3
        @test summary["pointing_error"]["seeds"]==[7,8,9]
        @test size(actual.map)==(48,3,3)
        for (i,seed) in enumerate((7,8,9))
            single=with_method(cfg,"operator";seed)
            check_map(actual.map[:,:,i],reference_map(single,skies[i]))
        end
    end
    h5open(joinpath(root,"paired_1","maps.h5")) do f
        attrs=HDF5.attributes(f)
        @test read(attrs["map_sky_index"])==[1,2,3]
        @test read(attrs["pointing_error_seeds"])==[7,8,9]
        @test read(attrs["convolution_method"])=="local_signal"
    end
    # Without seeds every sky shares one error, as in the operator method.
    shared=local_config("ideal";seed=7)
    _,actual=run_case(shared,"shared";input=three,sky_batch_size=2)
    _,expected=run_case(with_method(shared,"operator"),"shared_operator";input=three,sky_batch_size=2)
    same_run(actual,expected)
end

@testset "Many seeds on one sky" begin
    cfg=local_config("fourier";seeds=[3,1,4,1,5])
    summary,actual=run_case(cfg,"broadcast")
    @test summary["complete"] && summary["num_maps"]==5 && summary["num_skies"]==1
    # One expansion per ring, whatever the number of errors.
    @test summary["counts"]["local_signal_builds"]==summary["counts"]["ringd_builds"]
    for (i,seed) in enumerate((3,1,4,1,5))
        check_map(actual.map[:,:,i],reference_map(with_method(cfg,"operator";seed),skies[1]))
    end
    @test actual.map[:,:,2]≈actual.map[:,:,4] atol=1e-12 nans=true
    good=isfinite.(actual.map[:,1,1])
    @test maximum(abs,actual.map[good,:,1]-actual.map[good,:,2])>1e-6

    @testset "blocks, chunks, resume and plans" begin
        for (name,options) in (("split_rings",(;max_pixels=5)),("full_selection",(;selection=:full,chunk_capacity=256)),
                               ("one_band",(;band_rings=7,l_tile=1)))
            _,other=run_case(cfg,name;options...)
            same_run(other,actual)
        end
        target=joinpath(root,"resumed")
        partial=convolve_pointing_to_hdf5(cfg,inputs,target;controls...,band_limit=1)
        @test !partial["complete"]
        prefix=read_pointing_hdf5(joinpath(target,"maps.h5");require_complete=false)
        changed=deepcopy(cfg);changed["systematics"]["pointing_error"]["seeds"][2]=2
        @test_throws ArgumentError convolve_pointing_to_hdf5(changed,inputs,target;controls...,resume=true)
        plan=plan_pointing_convolution(cfg,inputs;resume_from=target,device_budget_bytes=1<<30)
        @test plan.metadata["convolution_method"]=="local_signal"
        @test convolve_pointing_to_hdf5(cfg,inputs,target;plan.options...)["complete"]
        resumed=read_pointing_hdf5(joinpath(target,"maps.h5"))
        same_run(resumed,actual)
        done=prefix.committed_pixels
        @test any(done) && isequal(prefix.map[done,:,:],resumed.map[done,:,:])
        # The automatic plan, and a reference plan taken from an operator run.
        plan=plan_pointing_convolution(cfg,inputs;device_budget_bytes=2<<30)
        target=joinpath(root,"planned")
        summary=convolve_pointing_to_hdf5(cfg,inputs,target;plan.options...)
        @test summary["complete"] && summary["estimated_peak_bytes"]<=2<<30
        same_run(read_pointing_hdf5(joinpath(target,"maps.h5")),actual)
        wide=with_method(cfg,"operator";seed=3)
        wide["systematics"]["pointing_error"]["sigma_x_rad"]*=1.5;wide["systematics"]["pointing_error"]["sigma_y_rad"]*=1.5
        run_case(wide,"wide_operator";max_pixels=7)
        referenced=deepcopy(cfg);referenced["convolution"]["pointing_reference_plan"]=joinpath(root,"wide_operator")
        plan=plan_pointing_convolution(referenced,inputs;device_budget_bytes=1<<30)
        target=joinpath(root,"referenced")
        convolve_pointing_to_hdf5(referenced,inputs,target;plan.options...)
        check_map(read_pointing_hdf5(joinpath(target,"maps.h5")).map,actual.map)
    end
    if length(CUDA.devices())>=2
        plan=plan_pointing_convolution(cfg,inputs;device_budget_bytes=1<<30,devices=[0,1],band_rings=2)
        target=joinpath(root,"parallel")
        summary=convolve_pointing_to_hdf5(cfg,inputs,target;plan.options...)
        @test summary["complete"] && summary["num_maps"]==5 && summary["num_skies"]==1
        @test summary["pointing_error"]["seeds"]==[3,1,4,1,5]
        same_run(read_pointing_hdf5(joinpath(target,"maps.h5")),actual)
    end
end

@testset "Float32" begin
    cfg=local_config("ideal";seeds=[7,8,9]);cfg["convolution"]["precision"]="Float32"
    _,actual=run_case(cfg,"float32";input=three)
    double=read_pointing_hdf5(joinpath(root,"paired_1","maps.h5"))
    same_scan(actual,double)
    check_map(actual.map,double.map;atol=1e-5)
end

@testset "Unsupported settings" begin
    rejected(change!;input=inputs)=(cfg=local_config("none";seeds=[1,2]);change!(cfg);
        @test_throws ArgumentError plan_pointing_convolution(cfg,input;device_budget_bytes=1<<30))
    # Two detectors with one name would draw the same random error.
    rejected(cfg->push!(cfg["detector"],deepcopy(only(cfg["detector"]))))
    rejected(cfg->cfg["convolution"]["method"]="other")
    rejected(cfg->cfg["convolution"]["method"]="operator")
    rejected(cfg->cfg["systematics"]["pointing_error"]["seed"]=1)
    rejected(cfg->nothing;input=three)
end
println("validation output: ",root)
