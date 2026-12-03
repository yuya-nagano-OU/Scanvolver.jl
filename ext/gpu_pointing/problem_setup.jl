# Shared by planning and execution so precision, HWP and group buffers agree.
function prepare_case_problem(cfg,input_dir;sky_batch_size,group_beams,detector_order,
                              beam_cache_budget=256<<20,sky_cache_budget=2<<30)
    sky_batch_size>0 || throw(ArgumentError("sky_batch_size must be positive"))
    sort(detector_order)==collect(eachindex(cfg["detector"])) || throw(ArgumentError("detector order must be a permutation"))
    h,c=cfg["harmonics"],cfg["convolution"];dets=cfg["detector"];ndet=length(dets)
    T=c["precision"]=="Float64" ? Float64 : c["precision"]=="Float32" ? Float32 :
        throw(ArgumentError("precision must be Float32 or Float64"))
    isfinite(c["rcond"]) && 0<=c["rcond"]<1 || throw(ArgumentError("invalid reciprocal-condition threshold"))
    ndet>0 || throw(ArgumentError("at least one detector is required"))
    use_hwp=hwp_enabled(cfg)
    weights=Float64[d["weight"] for d in dets]
    all(w->isfinite(w)&&w>0,weights) || throw(ArgumentError("detector weights must be positive and finite"))
    bank=H5SkyBank(joinpath(input_dir,"sky_alm.h5"),h["lmax"];coordinates=h["coordinates"])
    sky_cache=PackedSkyCache(bank;precision=T,budget=sky_cache_budget)
    observations=[observation(cfg,d) for d in dets]
    beam_bank=H5BeamBank(joinpath(input_dir,"beam_alm.h5"),h["lmax"])
    nsky=bank.nsky
    batch_size=min(nsky,sky_batch_size)
    cp=ConvolutionParams(nside_output=h["nside"],lstart=0,lstop=h["lmax"],lmax=h["lmax"],numofsky=batch_size,numofbeam=1,bnmax=h["bnmax"],κ=c["kappa"],HWP=use_hwp,HWP_rpm=use_hwp ? Float64(cfg["hwp"]["angular_speed_radpsec"])*60/(2pi) : nothing)
    beam_indices=Int[get(det,"beam_index",d) for (d,det) in enumerate(dets)]
    all(i->1<=i<=beam_bank.nbeam,beam_indices) || throw(ArgumentError("invalid beam index"))
    groups=detector_groups(detector_order,beam_indices,group_beams)
    mode_limit=use_hwp ? (cfg["scan"]["hwp"]=="ideal" ? 3 : 5) : 1
    group_moment_buffers=any(g->length(g)>1,groups) ? mode_limit : 0
    moment_buffers=mode_limit+group_moment_buffers
    physical_cp=cp
    beam_cache=PreparedBeamCache(beam_bank,physical_cp,cfg;precision=T,budget=beam_cache_budget)
    cp=SV._geometry_params(physical_cp,get_beam!(beam_cache,first(beam_indices)))
    mp=automatic_scan_plan(cp;beta_order=c["beta_order"],precision=T)
    (;h,c,dets,ndet,T,use_hwp,weights,bank,sky_cache,observations,beam_bank,nsky,batch_size,physical_cp,beam_indices,groups,mode_limit,group_moment_buffers,moment_buffers,beam_cache,cp,mp)
end

function pointing_fingerprint_settings(;selection,coverage_block,chunk_capacity,l_tile,batch_size,
        detector_order,workspace_limit,group_beams,T,group_moment_buffers)
    settings=Dict("selection"=>String(selection),"coverage_block"=>coverage_block,"chunk_capacity"=>chunk_capacity,
        "l_tile"=>l_tile,"sky_batch_size"=>batch_size,"detector_order"=>detector_order,
        "workspace_limit"=>workspace_limit,"group_beams"=>group_beams,"moment_batch_layout"=>"fused.v1",
        "cuda_version"=>string(pkgversion(CUDA)),"falcons_version"=>string(pkgversion(Falcons)))
    if T===Float32 && group_moment_buffers>0;settings["group_moment_accumulation"]="Float64.v1";end
    settings
end
