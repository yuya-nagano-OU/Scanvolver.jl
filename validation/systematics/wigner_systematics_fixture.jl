using Scanvolver, Falcons, CUDA, HDF5, Test, LinearAlgebra, TOML
const SV=Scanvolver
const OnTheFly=Base.get_extension(Scanvolver,:ScanvolverFalconsExt).GPUOnTheFly
include("../../test/wigner_tod_reference.jl")
CUDA.device!(0);CUDA.allowscalar(false)
root=abspath(only(ARGS));mkpath(root)
const LMAX=3
const NCOEFF=(LMAX+1)*(LMAX+2)÷2
function harmonics(seed)
    a=zeros(ComplexF64,3,NCOEFF)
    for m in 0:LMAX,l in m:LMAX,s in 1:3
        s>1 && l<2 && continue
        a[s,SV._packed_alm_index(l,m,LMAX)]=complex(sin(seed+.2l+.3m+.4s),
            m==0 ? 0.0 : cos(seed-.2l+.3m-.4s))/(l+1)^2
    end
    a
end
function write_inputs(dir,sky,beam)
    mkpath(dir)
    h5open(joinpath(dir,"sky_alm.h5"),"w") do f
        f["alm_teb"]=reshape(permutedims(sky),NCOEFF,3,1)
        HDF5.attributes(f)["coordinates"]="Ecliptic"
    end
    h5open(joinpath(dir,"beam_alm.h5"),"w") do f
        f["blm_teb"]=reshape(permutedims(beam),NCOEFF,3,1)
    end
end
raw_sky,raw_beam=harmonics(.2),harmonics(.6)
inputs=joinpath(root,"inputs");write_inputs(inputs,raw_sky,raw_beam)
function config(hwp,mode)
    Dict{String,Any}(
        "scan"=>Dict{String,Any}("mode"=>"interpolated","delta_time_s"=>30.0,
            "preset"=>"LiteBIRD","hwp"=>hwp,"start_time_simulation_s"=>100.,
            "output_coordinates"=>"Ecliptic","sampling_rate_hz"=>.02),
        "harmonics"=>Dict{String,Any}("nside"=>2,"lmax"=>LMAX,"bnmax"=>LMAX,"coordinates"=>"Ecliptic"),
        "convolution"=>Dict{String,Any}("precision"=>"Float64","kappa"=>2LMAX,"beta_order"=>16,
            "rcond"=>.001,"detector_pair"=>mode),
        "detector"=>[Dict{String,Any}("name"=>"gain_check","focal_theta_deg"=>1.,"focal_phi_deg"=>7.,
            "orientation_deg"=>13.,"pol_angle_rad"=>0.,"weight"=>1.,"start_time_s"=>200.,
            "duration_s"=>86400.,"beam_index"=>1)],
        "hwp"=>Dict{String,Any}("angular_speed_radpsec"=>.47,"start_angle_rad"=>.19,
            "lowell_hwp"=>"full_sum","mueller_0f"=>[[1.,.02,-.01,0],[.03,.04,.01,0],[-.02,.01,-.02,0],[0,0,0,-.9]],
            "mueller_2f"=>Dict("amplitude"=>fill(fill(.03,4),4),"phase"=>fill(fill(.2,4),4)),
            "mueller_4f"=>Dict("amplitude"=>fill(fill(.08,4),4),"phase"=>fill(fill(.7,4),4))),
        "systematics"=>Dict{String,Any}())
end
const controls=(;band_rings=3,coverage_block=16,chunk_capacity=128,l_tile=4,
    sky_batch_size=1,workspace_limit=64<<20,device_budget_bytes=1<<30,reclaim_per_band=false)
function gain_value(shared,local_settings,t;member=nothing,delta=false)
    # Explicit per-field priority, independent of the implementation's merge.
    function field(key)
        if member!==nothing
            local_member=get(local_settings,member,Dict())
            haskey(local_member,key) && return local_member[key]
            shared_member=get(shared,member,Dict())
            haskey(shared_member,key) && return shared_member[key]
        end
        haskey(local_settings,key) && return local_settings[key]
        get(shared,key,0.)
    end
    (delta ? 0. : 1.)+field("offset")+field("drift_per_s")*t+
        field("amplitude")*sin(2pi*field("frequency_hz")*t+field("phase_rad"))
end
function direct_reference(cfg)
    mode=cfg["convolution"]["detector_pair"]
    pair=mode!="none";hwp=cfg["scan"]["hwp"]!="none"
    cp=ConvolutionParams(nside_output=2,lmax=LMAX,lstop=LMAX,bnmax=LMAX,κ=2LMAX,
        numofbeam=pair ? 2 : 1,HWP=hwp,HWP_rpm=hwp ? cfg["hwp"]["angular_speed_radpsec"]*60/(2pi) : nothing)
    per_pixel=[Tuple{Vector{Float64},Float64}[] for _ in 1:cp.resol.numOfPixels]
    pointing_errors=SV._on_the_fly_pointing_errors(cfg)
    for (det,error) in zip(cfg["detector"],pointing_errors)
        # Construct physical analyzer beams directly.
        shared_angle=get(cfg["systematics"],"polarization_angle_error",Dict())
        local_angle=get(det,"polarization_angle_error",Dict())
        angle=get(local_angle,"angle_rad",get(shared_angle,"angle_rad",0.))
        angle_delta=get(cfg["convolution"],"polarization_angle_output","signal")=="delta"
        plus=copy(raw_beam)
        positive=(raw_beam[2,:].+im.*raw_beam[3,:]).*cis(2angle)
        negative=(raw_beam[2,:].-im.*raw_beam[3,:]).*cis(-2angle)
        plus[2,:].=(positive.+negative)./2
        plus[3,:].=(positive.-negative)./(2im)
        if angle_delta
            plus.-=raw_beam
        end
        if mode=="upair"
            e=copy(plus[2,:]);plus[2,:].=-plus[3,:];plus[3,:].=e
        end
        minus=copy(plus);minus[2:3,:].*=-1
        beams=pair ? [plus,minus] : [plus]
        if cfg["scan"]["hwp"]=="fourier"
            matrix(rows)=Float64[rows[r][c] for r in 1:4,c in 1:4]
            harmonic(key)=(amplitude=matrix(cfg["hwp"][key]["amplitude"]),phase=matrix(cfg["hwp"][key]["phase"]))
            beam=prepare_hwp_blm(cp,beams;lowell_hwp=:full_sum,
                mueller_0f=matrix(cfg["hwp"]["mueller_0f"]),mueller_2f=harmonic("mueller_2f"),mueller_4f=harmonic("mueller_4f"))
        elseif hwp
            beam=prepare_hwp_blm(cp,beams;lowell_hwp=:full_sum)
        else
            b=prepare_blm(cp,beams)
            beam=(;effective_bnmax=b.bnmax,modes=[:constant],components=[b])
        end
        obs=OnTheFly.observation(cfg,det)
        if hwp
            p,eta=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
        else
            result=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
            p=result isa Tuple ? first(result) : result
            eta=zeros(size(p,2))
        end
        apos=[SV.euler_zyz_from_R(SV.Rzyz(p[2,i],p[1,i],p[3,i])*pointing_test_rotation(SV._pointing_sample_offset(error,i)...)) for i in eachindex(eta)]
        tod=hwp_test_direct_tod(cp,raw_sky,beam,first.(apos),getindex.(apos,2),last.(apos),eta)
        @test maximum(abs,imag.(tod))<1e-11
        shared=get(cfg["systematics"],"gain_error",Dict()); local_settings=get(det,"gain_error",Dict())
        offsets=mode=="qpair" ? (0.,pi/2) : mode=="upair" ? (pi/4,3pi/4) : (0.,)
        times=Falcons.get_times(obs).-cfg["scan"]["start_time_simulation_s"]
        delta=get(cfg["convolution"],"gain_output","signal")=="delta"
        for i in eachindex(eta), member in eachindex(offsets)
            pidx=SV.ang2pixRing(cp.resol,p[1,i],p[2,i])
            # The non-HWP beam polarization convention rotates the analyzer angle
            # in the opposite sense to the HWP-demodulated convention.
            angle=2p[3,i]+4eta[i]+(hwp ? -2 : 2)*offsets[member]
            member_name=pair ? (member==1 ? "plus" : "minus") : nothing
            gain=gain_value(shared,local_settings,times[i];member=member_name,delta)
            weight=sqrt(det["weight"])
            push!(per_pixel[pidx],(weight*[1.,cos(angle),sin(angle)],weight*gain*real(tod[i,member])))
        end
    end
    reference=fill(NaN,cp.resol.numOfPixels,3,1)
    for (pixel,observed) in enumerate(per_pixel)
        isempty(observed) && continue
        design=reduce(vcat,permutedims(x[1]) for x in observed)
        angles=[atan(x[1][3],x[1][2]) for x in observed]
        weights=[x[1][1]^2 for x in observed]
        h2=sum(weights.*cis.(angles))/sum(weights);h4=sum(weights.*cis.(2angles))/sum(weights)
        normal=ComplexF64[1 .5conj(h2) .5h2; .5h2 .25 .25h4; .5conj(h2) .25conj(h4) .25]
        c=cond(normal);isfinite(c) && inv(c)>cfg["convolution"]["rcond"] || continue
        reference[pixel,:,1]=design\last.(observed)
    end
    reference
end
function check_map(actual,reference;atol=3e-11)
    mask=isfinite.(reference)
    @test mask==isfinite.(actual)
    @test any(mask)
    delta=maximum(abs,actual[mask]-reference[mask])
    @test delta<atol
    println("max map error ",delta);flush(stdout)
end
fixed=Dict("plus"=>Dict("offset"=>.013),"minus"=>Dict("offset"=>-.009))
dynamic=Dict{String,Any}("offset"=>.001,"amplitude"=>.005,"frequency_hz"=>.00017,
    "phase_rad"=>.2,"drift_per_s"=>1e-8,
    "plus"=>Dict("offset"=>.012,"amplitude"=>.008),"minus"=>Dict("offset"=>-.011,"phase_rad"=>2.1))
