using Scanvolver, Falcons, CUDA, HDF5, LinearAlgebra
const SV=Scanvolver
const OTF=Base.get_extension(Scanvolver,:ScanvolverFalconsExt).GPUOnTheFly
CUDA.device!(0);CUDA.allowscalar(false);BLAS.set_num_threads(1)
root=abspath(only(ARGS))
inputs=joinpath(root,"inputs")
h5open(joinpath(root,"fixture.h5"),"r") do file
    lmax=Int(read(HDF5.attributes(file)["lmax"]))
    raw_sky=read(file["sky"]);raw_beam=read(file["beam"])
    cfg=Dict{String,Any}(
        "scan"=>Dict{String,Any}("mode"=>"exact","preset"=>"LiteBIRD","hwp"=>"ideal",
            "start_time_simulation_s"=>0.,"output_coordinates"=>"Ecliptic","sampling_rate_hz"=>.02),
        "harmonics"=>Dict{String,Any}("nside"=>16,"lmax"=>lmax,"bnmax"=>2,"coordinates"=>"Ecliptic"),
        "convolution"=>Dict{String,Any}("precision"=>"Float64","kappa"=>16,
            "beta_order"=>16,"pointing_wigner_atol"=>1e-10,"rcond"=>.001),
        "detector"=>[Dict{String,Any}("name"=>"compare","focal_theta_deg"=>1.,"focal_phi_deg"=>7.,
            "orientation_deg"=>13.,"pol_angle_rad"=>0.,"weight"=>1.,"start_time_s"=>0.,
            "duration_s"=>365.25*86400,"beam_index"=>1)],
        "hwp"=>Dict{String,Any}("angular_speed_radpsec"=>.47,"start_angle_rad"=>.19,"lowell_hwp"=>"full_sum"))
    obs=OTF.observation(cfg,only(cfg["detector"]))
    p,eta=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
    # Independent SBM scan fields use the same nominal sample angles.
    h5open(joinpath(root,"scan.h5"),"w") do f
        f["theta"]=p[1,:];f["phi"]=p[2,:];f["psi"]=p[3,:];f["eta"]=eta
    end
    controls=(;band_rings=12,coverage_block=128,chunk_capacity=1<<17,l_tile=8,
        sky_batch_size=1,workspace_limit=256<<20,device_budget_bytes=8<<30,reclaim_per_band=false)
    rho=deg2rad(1/60)
    error=PointingError(dx=rho*cos(.73),dy=rho*sin(.73))
    for nside in (16,32)
        cfg["harmonics"]["nside"]=nside
        dir=joinpath(root,"nside"*string(nside));mkpath(dir)
        cp=ConvolutionParams(nside_output=nside,lmax=lmax,lstop=lmax,bnmax=2,κ=16,HWP=true,HWP_rpm=0.)
        theta,phi=similar(eta),similar(eta)
        for i in eachindex(eta)
            pix=SV.ang2pixRing(cp.resol,p[1,i],p[2,i])
            theta[i],phi[i]=SV.pix2angRing(cp.resol,pix)
        end
        buffer=build_ring_scan_buffer(cp,phi,theta,p[3,:];hwp_angle=eta)
        sky=prepare_alm(cp,raw_sky)
        beam=prepare_hwp_blm(cp,raw_beam;lowell_hwp=:full_sum)
        for (tag,err) in (("center_nominal",nothing),("center_pointing",error))
            elapsed=@elapsed convolve_to_hdf5(cp,buffer,sky,beam;pointing_error=err,
                output_path=joinpath(dir,tag*".h5"),beta_order=16,l_tile=8,
                rcond=.001,moment_method=:gemm)
            println("nside=",nside," ",tag," elapsed=",elapsed);flush(stdout)
        end
        for (tag,settings) in (("actual_nominal",Dict{String,Any}()),
            ("actual_pointing",Dict("pointing_error"=>Dict("dx_rad"=>error.dx,"dy_rad"=>error.dy))))
            case=deepcopy(cfg);case["systematics"]=settings
            elapsed=@elapsed summary=convolve_pointing_to_hdf5(case,inputs,joinpath(dir,tag);controls...)
            @assert summary["complete"]
            println("nside=",nside," ",tag," elapsed=",elapsed);flush(stdout)
        end
        # Differential gain with no HWP matches SBM's pair-difference model.
        # The same nominal physical trajectory and polarization angles are used.
        pair=deepcopy(cfg);pair["scan"]["hwp"]="none";pair["convolution"]["detector_pair"]="qpair"
        for (tag,settings) in (("gain_nominal",Dict{String,Any}()),
            ("gain_differential",Dict("gain_error"=>Dict("plus"=>Dict("offset"=>.001),"minus"=>Dict("offset"=>-.001)))))
            case=deepcopy(pair);case["systematics"]=settings
            elapsed=@elapsed summary=convolve_pointing_to_hdf5(case,inputs,joinpath(dir,tag);controls...)
            @assert summary["complete"]
            println("nside=",nside," ",tag," elapsed=",elapsed);flush(stdout)
        end
    end
end
