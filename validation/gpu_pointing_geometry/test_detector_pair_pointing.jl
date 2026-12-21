# Self-contained small pair regression: CPU Falcons pointings + explicitly
# supplied, independently generated LBS analyzer beams are the reference.
using Scanvolver,Falcons,CUDA,Healpix,HDF5,TOML,Test,LinearAlgebra
const _EXT=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
const _LBS=include("../../test/data/detector_pair_lbs.jl")
length(ARGS)==1 || error("usage: test_detector_pair_pointing.jl OUTPUT_DIR")
output=abspath(only(ARGS));ispath(output) && error("refusing overwrite $output");mkpath(output)
CUDA.device!(0);CUDA.allowscalar(false)

function pair_cfg(kind,T,mode)
    cfg=Dict{String,Any}(
        "scan"=>Dict{String,Any}("mode"=>"interpolated","delta_time_s"=>30.0,
            "preset"=>"LiteBIRD","hwp"=>kind,"start_time_simulation_s"=>0.,
            "output_coordinates"=>"Ecliptic","sampling_rate_hz"=>.02),
        "harmonics"=>Dict{String,Any}("nside"=>2,"lmax"=>6,"bnmax"=>6,"coordinates"=>"Ecliptic"),
        "convolution"=>Dict{String,Any}("precision"=>string(T),"kappa"=>2,"beta_order"=>16,
            "rcond"=>.001,"detector_pair"=>String(mode)),
        "detector"=>[Dict{String,Any}("name"=>"base-Qp","focal_theta_deg"=>1.,
            "focal_phi_deg"=>7.,"orientation_deg"=>13.,"pol_angle_rad"=>0.,"weight"=>1.,
            "start_time_s"=>0.,"duration_s"=>7*86400.,"beam_index"=>1)],
        "hwp"=>Dict{String,Any}("angular_speed_radpsec"=>.47,"start_angle_rad"=>.19,
                                "lowell_hwp"=>"full_sum"))
    if kind=="mueller"
        cfg["hwp"]["mueller"]=[[1.,.02,-.01,0],[.03,.94,.04,0],[-.02,.01,-.88,0],[0,0,0,-.9]]
    elseif kind=="fourier"
        cfg["hwp"]["mueller_0f"]=[[1.,.02,-.01,0],[.03,.04,.01,0],[-.02,.01,-.02,0],[0,0,0,-.9]]
        cfg["hwp"]["mueller_2f"]=Dict("amplitude"=>fill(fill(.03,4),4),"phase"=>fill(fill(.2,4),4))
        cfg["hwp"]["mueller_4f"]=Dict("amplitude"=>fill(fill(.08,4),4),"phase"=>fill(fill(.7,4),4))
    end
    cfg
end

function reference_map(cfg,rawskies,mode,T,path)
    g=_EXT.GPUOnTheFly
    # Integer trajectory weights are represented by repeated CPU samples.
    # Applying the two explicit beams to this concatenation is the joint
    # four-analyzer reference for two trajectories, independently of the
    # on-the-fly pair/group sufficient-statistic combination.
    points,etas=Matrix{Float64}[],Vector{Float64}[]
    for det in cfg["detector"]
        w=Float64(det["weight"])
        isinteger(w) && w>0 || error("reference requires positive integer weights")
        obs=g.observation(cfg,det)
        pointing,angle=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
        for _ in 1:Int(w)
            push!(points,pointing);push!(etas,angle===nothing ? Float64[] : angle)
        end
    end
    pointings=hcat(points...);eta=vcat(etas...)
    use_hwp=cfg["scan"]["hwp"]!="none"
    cp=ConvolutionParams(nside_output=2,lmax=6,lstop=6,bnmax=6,κ=2,numofsky=3,numofbeam=2,
        HWP=use_hwp,HWP_rpm=use_hwp ? cfg["hwp"]["angular_speed_radpsec"]*60/(2pi) : nothing)
    buffer=use_hwp ? build_ring_scan_buffer(cp,pointings[2,:],pointings[1,:],pointings[3,:];hwp_angle=eta) :
                     build_ring_scan_buffer(cp,pointings[2,:],pointings[1,:],pointings[3,:])
    beams=mode===:qpair ? [_LBS.Qp,_LBS.Qm] : [_LBS.Up,_LBS.Um]
    # Independent of the production cfg parser: construct HWP tables here
    # and call the core preparation API directly.
    matrix(rows)=Float64[rows[r][c] for r in 1:4,c in 1:4]
    harmonic(key)=(amplitude=matrix(cfg["hwp"][key]["amplitude"]),
                   phase=matrix(cfg["hwp"][key]["phase"]))
    kind=cfg["scan"]["hwp"]
    response=kind=="mueller" ? (;mueller=matrix(cfg["hwp"]["mueller"])) :
        kind=="fourier" ? (;mueller_0f=matrix(cfg["hwp"]["mueller_0f"]),
                           mueller_2f=harmonic("mueller_2f"),mueller_4f=harmonic("mueller_4f")) : (;)
    prepared=use_hwp ? prepare_hwp_blm(cp,beams;precision=T,lowell_hwp=:full_sum,response...) :
                      prepare_blm(cp,beams;precision=T)
    alm=prepare_alm(cp,rawskies;precision=T)
    labels,offsets=mode===:qpair ? (("Qp","Qm"),(0.,pi/2)) : (("Up","Um"),(pi/4,3pi/4))
    convolve_detector_groups_to_hdf5(cp,buffer,alm,prepared;output_path=path,
        detector_labels=labels,detector_offsets=offsets,detector_weights=ones(2),
        beta_order=16,l_tile=4,rcond=.001,map_precision=Float64,reclaim_interval=0)
    h5open(path) do f
        read(f["map"])[:,:,1,:]
    end
end

inputs=joinpath(output,"inputs");mkpath(inputs)
i=zeros(ComplexF64,3,28);p=copy(i)
i[1,1]=1.;i[1,9]=.2+.1im;p[2,3]=.3;p[3,10]=.1-.05im
rawskies=[i,p,i+p]
h5open(joinpath(inputs,"sky_alm.h5"),"w") do f
    f["alm_teb"]=cat((permutedims(s,(2,1)) for s in rawskies)...;dims=3)
    HDF5.attributes(f)["coordinates"]="Ecliptic"
end
h5open(joinpath(inputs,"beam_alm.h5"),"w") do f
    f["blm_teb"]=reshape(permutedims(_LBS.Qp,(2,1)),28,3,1)
end
settings=(;band_rings=8,coverage_block=16,chunk_capacity=4096,l_tile=4,sky_batch_size=3,
    device_budget_bytes=2<<30,reclaim_per_band=false)
metrics=Dict{String,Any}()
@testset "on-the-fly matched pairs versus explicit CPU-pointing beams" begin
    for T in (Float64,Float32),kind in ("none","ideal","mueller","fourier"),mode in (:qpair,:upair)
        T===Float32 && kind in ("mueller","fourier") && continue
        key="$(kind)_$(mode)_$(T)";cfg=pair_cfg(kind,T,mode)
        # Independent explicit beam application and CPU-generated pointings.
        reference=reference_map(cfg,rawskies,mode,T,joinpath(output,key*"_reference.h5"))
        dir=joinpath(output,key)
        summary=convolve_pointing_to_hdf5(cfg,inputs,dir;settings...)
        actual=read_pointing_hdf5(joinpath(dir,"maps.h5"))
        @test summary["complete"]
        @test summary["detector_pair"]==String(mode)
        @test summary["beam_bank"]["hyperslab_reads"]==1
        @test summary["counts"]["selected_hits"]==12096
        @test sum(actual.hits)==12096
        @test sum(actual.weight_sum)==2*12096
        @test maximum(abs,actual.h2)==0
        if kind in ("none","ideal")
            # Without HWP both I/P use the one constant kernel. Ideal HWP
            # uses constant only for I and cos4/sin4 only for P.
            factor=kind=="none" ? 2 : 1
            @test summary["counts"]["beam_applications"]==factor*summary["counts"]["operator_builds"]
        end
        @test isfinite.(actual.map)==isfinite.(reference)
        valid=isfinite.(reference);@test any(valid)
        scale=max(maximum(abs,reference[valid]),1)
        error=maximum(abs,actual.map[valid]-reference[valid])/scale
        @test error<(T===Float32 ? 3e-5 : 3e-10)
        if kind in ("none","ideal")
            # Separate physical I and P before rounding: no common-I subtraction.
            @test maximum(abs,actual.map[:,2:3,1][isfinite.(actual.map[:,2:3,1])]) < (T===Float32 ? 1e-12 : 1e-13)
            @test maximum(abs,actual.map[:,2:3,2][isfinite.(actual.map[:,2:3,2])]) > 1e-3
        end
        h5open(joinpath(dir,"maps.h5")) do f
            @test read(HDF5.attributes(f)["analyzers_per_trajectory"])==2
            @test read(HDF5.attributes(f)["detector_pair"])==String(mode)
        end
        metrics[key]=Dict("maximum_map_error"=>error,"counts"=>summary["counts"])
    end
end
@testset "pair grouping, planning and saved-block resume" begin
    cfg=pair_cfg("ideal",Float32,:upair)
    second=deepcopy(only(cfg["detector"]));second["name"]="base-Qp-2"
    second["orientation_deg"]=31.;second["weight"]=2.5
    push!(cfg["detector"],second)
    a=convolve_pointing_to_hdf5(cfg,inputs,joinpath(output,"grouped");settings...,group_beams=true)
    b=convolve_pointing_to_hdf5(cfg,inputs,joinpath(output,"individual");settings...,group_beams=false)
    x=read_pointing_hdf5(joinpath(output,"grouped/maps.h5"))
    y=read_pointing_hdf5(joinpath(output,"individual/maps.h5"))
    @test a["complete"] && b["complete"]
    @test x.hits==y.hits && x.weight_sum==y.weight_sum
    @test isfinite.(x.map)==isfinite.(y.map)
    v=isfinite.(x.map);@test any(v)
    @test maximum(abs,x.map[v]-y.map[v])<3e-5
    weighted=deepcopy(cfg);weighted["detector"][2]["weight"]=2.0
    reference=reference_map(weighted,rawskies,:upair,Float32,joinpath(output,"four_analyzer_reference.h5"))
    joint=convolve_pointing_to_hdf5(weighted,inputs,joinpath(output,"four_analyzer_joint");settings...)
    combined=read_pointing_hdf5(joinpath(output,"four_analyzer_joint/maps.h5"))
    @test joint["complete"] && isfinite.(combined.map)==isfinite.(reference)
    valid=isfinite.(reference)
    @test maximum(abs,combined.map[valid]-reference[valid])<3e-5
    plan=plan_pointing_convolution(cfg,inputs;band_rings=4,coverage_block=16,chunk_capacity=4096,
        l_tile=4,sky_batch_size=3,device_budget_bytes=2<<30)
    @test plan.metadata["detector_pair"]=="upair"
    dir=joinpath(output,"resumed")
    first=convolve_pointing_to_hdf5(cfg,inputs,dir;plan.options...,band_limit=1,reclaim_per_band=false)
    @test !first["complete"]
    snapshot=read(joinpath(dir,"maps.h5"))
    for mode in ("qpair","none")
        wrong=deepcopy(cfg);wrong["convolution"]["detector_pair"]=mode
        @test_throws ArgumentError convolve_pointing_to_hdf5(wrong,inputs,dir;
            plan.options...,resume=true,reclaim_per_band=false)
        @test read(joinpath(dir,"maps.h5"))==snapshot
    end
    last=convolve_pointing_to_hdf5(cfg,inputs,dir;plan.options...,resume=true,reclaim_per_band=false)
    @test last["complete"] && last["resumed_blocks"]==1
    z=read_pointing_hdf5(joinpath(dir,"maps.h5"))
    @test z.hits==x.hits && isfinite.(z.map)==isfinite.(x.map)
    @test maximum(abs,z.map[v]-x.map[v])<3e-5
end
open(io->TOML.print(io,metrics;sorted=true),joinpath(output,"checks.toml"),"w")
