# Matched-pair runs: one GPU versus two GPU workers plus verified merge, and
# ordinary (non-crash) resume on one and two GPUs. Covers qpair/upair, several
# base trajectories (four or six analyzers), unequal trajectory weights, one
# shared beam group and mixed beam groups, Float64/Float32, ideal, Mueller and
# no HWP, and the I-only/P-only/I+P skies. The two-trajectory Float64 case is
# also checked against the independent CPU-pointing four-analyzer reference.
#
# usage: julia --project=validation/gpu_pointing_geometry \
#            validation/gpu_pointing_geometry/test_detector_pair_parallel.jl NEW_OUTPUT_DIR
using Scanvolver,Falcons,CUDA,Healpix,HDF5,TOML,Test,LinearAlgebra
const _EXT=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
const _LBS=include("../../test/data/detector_pair_lbs.jl")
length(ARGS)==1 || error("usage: test_detector_pair_parallel.jl OUTPUT_DIR")
output=abspath(only(ARGS));ispath(output) && error("refusing overwrite $output");mkpath(output)
CUDA.ndevices()>=2 || error("this check needs two CUDA devices")
CUDA.device!(0);CUDA.allowscalar(false)

trajectory(name,theta,phi,orient,weight,beam)=Dict{String,Any}("name"=>name,
    "focal_theta_deg"=>theta,"focal_phi_deg"=>phi,"orientation_deg"=>orient,
    "pol_angle_rad"=>0.,"weight"=>weight,"start_time_s"=>0.,"duration_s"=>7*86400.,
    "beam_index"=>beam)

function pair_cfg(kind,T,mode,detectors)
    cfg=Dict{String,Any}(
        "scan"=>Dict{String,Any}("mode"=>"interpolated","delta_time_s"=>30.0,
            "preset"=>"LiteBIRD","hwp"=>kind,"start_time_simulation_s"=>0.,
            "output_coordinates"=>"Ecliptic","sampling_rate_hz"=>.02),
        "harmonics"=>Dict{String,Any}("nside"=>2,"lmax"=>6,"bnmax"=>6,"coordinates"=>"Ecliptic"),
        "convolution"=>Dict{String,Any}("precision"=>string(T),"kappa"=>2,"beta_order"=>16,
            "rcond"=>.001,"detector_pair"=>String(mode)),
        "detector"=>detectors,
        "hwp"=>Dict{String,Any}("angular_speed_radpsec"=>.47,"start_angle_rad"=>.19,
                                "lowell_hwp"=>"full_sum"))
    kind=="mueller" && (cfg["hwp"]["mueller"]=[[1.,.02,-.01,0],[.03,.94,.04,0],[-.02,.01,-.88,0],[0,0,0,-.9]])
    cfg
end

# Independent joint reference (ideal HWP, one beam): CPU Falcons pointings of all
# trajectories, integer weights as repeated samples, two explicit LBS analyzer beams.
function reference_map(cfg,rawskies,mode,T,path)
    g=_EXT.GPUOnTheFly
    points,etas=Matrix{Float64}[],Vector{Float64}[]
    for det in cfg["detector"]
        w=Float64(det["weight"]);isinteger(w) && w>0 || error("integer weights only")
        det["beam_index"]==1 || error("reference supports beam 1 only")
        obs=g.observation(cfg,det)
        pointing,angle=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
        for _ in 1:Int(w)
            push!(points,pointing);push!(etas,angle===nothing ? Float64[] : angle)
        end
    end
    pointings=hcat(points...);eta=vcat(etas...)
    cfg["scan"]["hwp"]=="ideal" || error("reference here is for the ideal HWP")
    cp=ConvolutionParams(nside_output=2,lmax=6,lstop=6,bnmax=6,κ=2,numofsky=3,numofbeam=2,
        HWP=true,HWP_rpm=cfg["hwp"]["angular_speed_radpsec"]*60/(2pi))
    buffer=build_ring_scan_buffer(cp,pointings[2,:],pointings[1,:],pointings[3,:];hwp_angle=eta)
    beams=mode===:qpair ? [_LBS.Qp,_LBS.Qm] : [_LBS.Up,_LBS.Um]
    prepared=prepare_hwp_blm(cp,beams;precision=T,lowell_hwp=:full_sum)
    alm=prepare_alm(cp,rawskies;precision=T)
    labels,offsets=mode===:qpair ? (("Qp","Qm"),(0.,pi/2)) : (("Up","Um"),(pi/4,3pi/4))
    convolve_detector_groups_to_hdf5(cp,buffer,alm,prepared;output_path=path,
        detector_labels=labels,detector_offsets=offsets,detector_weights=ones(2),
        beta_order=16,l_tile=4,rcond=.001,map_precision=Float64,reclaim_interval=0)
    h5open(f->read(f["map"])[:,:,1,:],path)
end

inputs=joinpath(output,"inputs");mkpath(inputs)
i=zeros(ComplexF64,3,28);p=copy(i)
i[1,1]=1.;i[1,9]=.2+.1im;p[2,3]=.3;p[3,10]=.1-.05im
rawskies=[i,p,i+p]  # I-only, P-only, I+P
h5open(joinpath(inputs,"sky_alm.h5"),"w") do f
    f["alm_teb"]=cat((permutedims(s,(2,1)) for s in rawskies)...;dims=3)
    HDF5.attributes(f)["coordinates"]="Ecliptic"
end
# Two distinct input beams: the Q+ LBS beam and a second, differently shaped beam.
h5open(joinpath(inputs,"beam_alm.h5"),"w") do f
    f["blm_teb"]=cat(permutedims(_LBS.Qp,(2,1)),permutedims(_LBS.Up,(2,1));dims=3)
end
settings=(;band_rings=2,coverage_block=16,chunk_capacity=4096,l_tile=4,sky_batch_size=3,
    device_budget_bytes=2<<30,reclaim_per_band=false)

const FLOAT_KEYS=("map","weighted_rhs","h2","h4","detector_psi2_sum","detector_psi4_sum","inverse_condition")
const EXACT_KEYS=("hits","weight_sum","pixel_blocks","block_completed","block_hits_verified",
                  "block_selected_hits","block_valid_pixels","prepass_expected_hits","prepass_completed","run_state")
const PAIR_ATTRS=("detector_pair","analyzers_per_trajectory","detector_diagnostics_scope",
                  "pair_operator_convention","detector_weights","detectors","precision",
                  "statistics_precision","hwp_response","run_fingerprint")
datasets(path)=h5open(f->Dict(k=>read(f[k]) for k in (FLOAT_KEYS...,EXACT_KEYS...)),path)
attrs(path)=h5open(path) do f
    a=HDF5.attributes(f)
    Dict(k=>read(a[k]) for k in PAIR_ATTRS if haskey(a,k))
end

function compare(a,b,T)
    x=datasets(a);y=datasets(b);worst=Dict{String,Float64}()
    for k in EXACT_KEYS
        @test x[k]==y[k]
    end
    tol=T===Float64 ? 1e-12 : 1e-5
    for k in FLOAT_KEYS
        u=x[k];v=y[k]
        @test isequal(isfinite.(u),isfinite.(v))
        m=isfinite.(u);scale=max(maximum(abs,u[m];init=0.0),1e-300)
        err=maximum(abs,u[m]-v[m];init=0.0)/scale
        @test err<tol
        worst[k]=err
    end
    @test all(k->haskey(attrs(a),k),("detector_pair","analyzers_per_trajectory","run_fingerprint"))
    @test attrs(a)==attrs(b)
    worst
end

cases=[
    ("qpair_ideal_F64_two_traj_same_beam_w1_w2",:qpair,"ideal",Float64,
        [trajectory("A",1.,7.,13.,1.,1),trajectory("B",1.,7.,31.,2.,1)],true),
    ("upair_mueller_F64_three_traj_mixed_beams",:upair,"mueller",Float64,
        [trajectory("A",1.,7.,13.,1.,1),trajectory("B",1.,7.,31.,2.5,1),trajectory("C",2.,100.,57.,.5,2)],true),
    ("qpair_none_F32_three_traj_mixed_beams",:qpair,"none",Float32,
        [trajectory("A",1.,7.,13.,1.,1),trajectory("B",1.,7.,31.,2.5,1),trajectory("C",2.,100.,57.,.5,2)],true),
    ("upair_ideal_F32_two_traj_ungrouped",:upair,"ideal",Float32,
        [trajectory("A",1.,7.,13.,1.,1),trajectory("B",1.,7.,31.,2.5,1)],false),
]
metrics=Dict{String,Any}()
@testset "matched pairs: single GPU, two-GPU merge and resume" begin
    for (name,mode,kind,T,dets,grouped) in cases
        cfg=pair_cfg(kind,T,mode,dets);base=joinpath(output,name)
        opts=(;settings...,group_beams=grouped)
        single=convolve_pointing_to_hdf5(cfg,inputs,joinpath(base,"single");opts...)
        @test single["complete"] && single["detector_pair"]==String(mode)
        nblocks=size(h5read(joinpath(base,"single/maps.h5"),"pixel_blocks"),1)
        @test nblocks>=4
        base_hits=sum(Int(round(d["duration_s"]*.02)) for d in dets)
        @test single["counts"]["selected_hits"]==base_hits
        s=datasets(joinpath(base,"single/maps.h5"))
        @test sum(s["hits"])==base_hits
        @test sum(s["weight_sum"])≈2*sum(d["weight"]*round(d["duration_s"]*.02) for d in dets)
        # Two GPU workers and verified merge.
        par=convolve_pointing_to_hdf5(cfg,inputs,joinpath(base,"parallel");opts...,devices=[0,1])
        @test par["complete"] && par["devices"]==[0,1]
        shards=[joinpath(base,"parallel/gpu_$(d)/maps.h5") for d in 0:1]
        done=[count(==(1),h5read(sh,"block_completed")) for sh in shards]
        @test all(>(0),done) && sum(done)==nblocks
        w_par=compare(joinpath(base,"single/maps.h5"),joinpath(base,"parallel/maps.h5"),T)
        # Ordinary resume on one GPU: first band only, then complete.
        one=joinpath(base,"resume_single")
        a=convolve_pointing_to_hdf5(cfg,inputs,one;opts...,band_limit=1)
        @test !a["complete"]
        b=convolve_pointing_to_hdf5(cfg,inputs,one;opts...,resume=true)
        @test b["complete"] && b["resumed_blocks"]==1
        w_res=compare(joinpath(base,"single/maps.h5"),joinpath(one,"maps.h5"),T)
        # Ordinary resume on two GPUs: one block per worker, then complete and merge.
        two=joinpath(base,"resume_parallel")
        c=convolve_pointing_to_hdf5(cfg,inputs,two;opts...,devices=[0,1],band_limit=2)
        @test !c["complete"]
        d=convolve_pointing_to_hdf5(cfg,inputs,two;opts...,devices=[0,1],resume=true)
        @test d["complete"]
        w_res2=compare(joinpath(base,"single/maps.h5"),joinpath(two,"maps.h5"),T)
        # Re-running a completed two-GPU output resumes every block and changes nothing.
        before=datasets(joinpath(base,"parallel/maps.h5"))
        e=convolve_pointing_to_hdf5(cfg,inputs,joinpath(base,"parallel");opts...,devices=[0,1],resume=true)
        @test e["complete"] && e["resumed_blocks"]==nblocks
        @test isequal(datasets(joinpath(base,"parallel/maps.h5")),before)  # isequal: unobserved pixels are NaN
        # I-only input stays out of Q/U (ideal/none HWP); P-only is retained.
        if kind in ("none","ideal")
            m=s["map"]
            @test maximum(abs,filter(isfinite,m[:,2:3,1]))<(T===Float32 ? 1e-12 : 1e-13)
            @test maximum(abs,filter(isfinite,m[:,2:3,2]))>1e-3
        end
        entry=Dict{String,Any}("blocks"=>nblocks,"shard_blocks"=>done,
            "parallel_vs_single"=>w_par,"resume_single_vs_single"=>w_res,
            "resume_parallel_vs_single"=>w_res2,
            "counts_single"=>single["counts"])
        if name=="qpair_ideal_F64_two_traj_same_beam_w1_w2"
            reference=reference_map(cfg,rawskies,mode,T,joinpath(base,"four_analyzer_reference.h5"))
            got=read_pointing_hdf5(joinpath(base,"parallel/maps.h5")).map
            @test isfinite.(got)==isfinite.(reference)
            v=isfinite.(reference);scale=max(maximum(abs,reference[v]),1)
            err=maximum(abs,got[v]-reference[v])/scale
            @test err<3e-10
            entry["parallel_vs_independent_four_analyzer_reference"]=err
        end
        metrics[name]=entry
    end
end
open(io->TOML.print(io,metrics;sorted=true),joinpath(output,"checks.toml"),"w")
println("PAIR_PARALLEL_DONE")
