# Independent validation route: CPU Falcons pointings -> existing RingScanBuffer
# angles/moments -> contract each detector separately -> add weighted raw RHS.
# No GPUPointingGeometry/GPURawMoments/GPUOnTheFly helpers are used here.
module BufferReference
using CUDA,Falcons,Scanvolver,HDF5,TOML,LinearAlgebra
const SV=Scanvolver
export buffer_reference
function buffer_reference(cfg,input_dir,output;device=0,precision=Float64,beta_max=nothing)
    T=precision
    CUDA.device!(device);CUDA.allowscalar(false)
    h,c=cfg["harmonics"],cfg["convolution"]
    use_hwp=cfg["scan"]["hwp"]!="none"
    raw=h5read(joinpath(input_dir,"sky_alm.h5"),"alm_teb")
    beams=h5read(joinpath(input_dir,"beam_alm.h5"),"blm_teb")
    ns=size(raw,3);nd=length(cfg["detector"]);np=12h["nside"]^2
    cp=ConvolutionParams(nside_output=h["nside"],lstart=0,lstop=h["lmax"],lmax=h["lmax"],numofsky=ns,numofbeam=1,bnmax=h["bnmax"],κ=c["kappa"],HWP=use_hwp,HWP_rpm=use_hwp ? Float64(cfg["hwp"]["angular_speed_radpsec"])*60/(2pi) : nothing)
    physical_cp=cp
    blms=map(enumerate(cfg["detector"])) do (i,d)
        beam=permutedims(beams[:,:,get(d,"beam_index",i)],(2,1))
        if !use_hwp
            prepare_blm(cp,[beam];precision=T)
        else
            hw=cfg["hwp"];kind=cfg["scan"]["hwp"]
            mat(rows)=permutedims(hcat([Float64.(row) for row in rows]...))
            harmonic(key)=haskey(hw,key) ? (amplitude=mat(hw[key]["amplitude"]),phase=mat(hw[key]["phase"])) : nothing
            kwargs=kind=="ideal" ? (;) : kind=="mueller" ? (;mueller=mat(hw["mueller"])) :
                (;mueller_0f=mat(hw["mueller_0f"]),mueller_2f=harmonic("mueller_2f"),mueller_4f=harmonic("mueller_4f"))
            prepare_hwp_blm(cp,[beam];precision=T,lowell_hwp=Symbol(get(hw,"lowell_hwp","shifted")),kwargs...)
        end
    end
    cp=SV._geometry_params(physical_cp,blms[1])
    mp=automatic_scan_plan(cp;beta_order=c["beta_order"],precision=T)
    beta_max===nothing || (mp=ScanMomentPlan(kappa=mp.kappa,nmax=mp.nmax,beta_order=mp.beta_order,beta_max=beta_max,precision=T))
    alm=prepare_alm(cp,[permutedims(raw[:,:,s],(2,1)) for s in 1:ns];precision=T)
    buffers=map(cfg["detector"]) do d
        scan,inst=satellite_preset(Symbol(cfg["scan"]["preset"]))
        q=detector_quat(deg2rad(d["focal_theta_deg"]),deg2rad(d["focal_phi_deg"]);ψ=deg2rad(d["orientation_deg"]))
        det=DetectorInfo(name=d["name"],sampling_rate_hz=cfg["scan"]["sampling_rate_hz"],quat=q)
        delta=cfg["scan"]["mode"]=="exact" ? nothing : cfg["scan"]["delta_time_s"]
        (delta!==nothing || use_hwp) && !haskey(cfg["scan"],"start_time_simulation_s") && throw(ArgumentError("reference requires a common explicit simulation time origin"))
        hwp=use_hwp ? IdealHWP(ang_speed_radpsec=cfg["hwp"]["angular_speed_radpsec"],
            start_angle_rad=get(cfg["hwp"],"start_angle_rad",0.0)+get(d,"hwp_angle_offset_rad",0.0)) : nothing
        obs=Observation(scan,inst,det;start_time_s=d["start_time_s"],duration_s=d["duration_s"],delta_time_s=delta,hwp=hwp,
                        start_time_simulation_s=get(cfg["scan"],"start_time_simulation_s",use_hwp ? 0.0 : d["start_time_s"]))
        coords=cfg["scan"]["output_coordinates"]=="Galactic" ? Galactic : Ecliptic
        pt,eta=get_pointings(obs;detector_idx=1,output_coordinate_system=coords)
        use_hwp ? build_ring_scan_buffer(physical_cp,pt[2,:],pt[1,:],pt[3,:];hwp_angle=eta) :
                  build_ring_scan_buffer(cp,pt[2,:],pt[1,:],pt[3,:])
    end
    context=SV.prepare_context(cp,alm,build_wigner_chebyshev_table_cpu(cp,mp),device,T)
    maps=fill(NaN,np,3,ns);allrhs=zeros(ComplexF64,np,2,ns)
    allhits=zeros(Int64,np,nd);allweight=zeros(np);allh2=zeros(ComplexF64,np);allh4=copy(allh2);all_ic=zeros(np)
    try
        for ring in 1:ring_count(cp)
            geo=ring_geometry(cp,ring);dest=geo.first_pixel:geo.first_pixel+geo.pixel_count-1
            rhs=zeros(ComplexF64,ns,1,geo.pixel_count,2);weight=zeros(geo.pixel_count)
            e2=zeros(ComplexF64,geo.pixel_count);e4=copy(e2)
            ringd=ringd_blocks_recursion_gpu!(context.ringd,cp,geo.theta)
            fft_cache=SV._SkyRingFFTPlanCache()
            try
                for (d,info) in enumerate(cfg["detector"])
                    active,angles=make_ring_angles(physical_cp,geo,buffers[d]);active===nothing && continue
                    positions=Int.(Array(active.positions));hits=[a.num for a in angles];scale=info["weight"].*hits
                    moments=SV._pipeline_moments(mp,angles,blms[d];method=:gemm)
                    acc=CUDA.zeros(Complex{T},ns,1,length(positions),2)
                    try
                        for lf in cp.lstart:8:cp.lstop
                            ll=min(lf+7,cp.lstop)
                            sky=build_sky_ring_gpu(cp,ringd,context.alm,geo.phi_pixels,lf,ll;plan_cache=fft_cache)
                            selected=select_active_sky_ring_gpu(sky,active)
                            try
                                for (j,moment) in enumerate(moments)
                                    kernel=build_effective_kernel_gpu(context.table,moment,lf,ll)
                                    effective=apply_beams_gemm_gpu(context.table,kernel,SV._beam_component(blms[d],j),lf,ll)
                                    try
                                        accumulate_convolution_tile_gemm_gpu!(acc,selected,effective)
                                    finally
                                        CUDA.unsafe_free!(kernel);CUDA.unsafe_free!(effective)
                                    end
                                end
                            finally
                                free_active_sky_ring!(selected,sky);CUDA.unsafe_free!(sky)
                            end
                        end
                        rhs[:,:,positions,:].+=Array(acc).*reshape(scale,1,1,:,1)
                        weight[positions].+=scale
                        e2[positions].+=info["weight"].*[sum(cis(2*(a.ψ[i]+(use_hwp ? 2*a.η[i] : 0.0))) for i in 1:a.num) for a in angles]
                        e4[positions].+=info["weight"].*[sum(cis(4*(a.ψ[i]+(use_hwp ? 2*a.η[i] : 0.0))) for i in 1:a.num) for a in angles]
                        allhits[geo.first_pixel.+positions.-1,d]=hits
                    finally
                        CUDA.unsafe_free!(acc);foreach(CUDA.unsafe_free!,moments);CUDA.unsafe_free!(active.positions)
                    end
                end
            finally
                CUDA.synchronize();SV._release_sky_ring_fft_plans!(fft_cache)
            end
            allrhs[dest,:,:]=permutedims(rhs[:,1,:,:],(2,3,1))
            allweight[dest]=weight
            for p in 1:geo.pixel_count
                weight[p]>0 || continue
                a,b=e2[p]/weight[p],e4[p]/weight[p]
                allh2[dest[p]]=a;allh4[dest[p]]=b
                basis=ComplexF64[1 conj(a)/2 a/2;a/2 .25 b/4;conj(a)/2 conj(b)/4 .25]
                ic=inv(cond(basis));all_ic[dest[p]]=isfinite(ic) ? ic : 0
                ic>c["rcond"] || continue
                normal=[weight[p] real(e2[p]) imag(e2[p]);real(e2[p]) (weight[p]+real(e4[p]))/2 imag(e4[p])/2;imag(e2[p]) imag(e4[p])/2 (weight[p]-real(e4[p]))/2]
                for s in 1:ns
                    b0,b2=rhs[s,1,p,1],rhs[s,1,p,2]
                    maps[dest[p],:,s]=normal\[real(b0),real(b2),imag(b2)]
                end
            end
        end
    finally
        SV.free_context(context)
    end
    ispath(output) && error("refusing reference overwrite")
    h5open(output,"w") do f
        for (key,value) in (("map",maps),("weighted_rhs",allrhs),("hits",allhits),("weight_sum",allweight),("h2",allh2),("h4",allh4),("inverse_condition",all_ic))
            f[key]=value
        end
    end
    output
end
end
