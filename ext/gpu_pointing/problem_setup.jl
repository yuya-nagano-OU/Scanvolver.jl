# Reuse the authenticated numerical interval and pixel partition of a measured
# run. A reference may be partial: its science plan is committed after the
# full coverage prepass and before the first map block.
function read_pointing_reference(cfg)
    path=get(cfg["convolution"],"pointing_reference_plan",nothing)
    path===nothing && return nothing
    path isa AbstractString && !isempty(path) ||
        throw(ArgumentError("pointing_reference_plan must name a measured maps.h5 or output directory"))
    reference=read_checkpoint_plan(isdir(path) ? joinpath(path,"maps.h5") : path)
    reference.science!==nothing ||
        throw(ArgumentError("pointing_reference_plan has no measured science plan"))
    config=TOML.parse(reference.provenance)["config"]
    cfg["harmonics"]==config["harmonics"] &&
        cfg["convolution"]["precision"]==config["convolution"]["precision"] ||
        throw(ArgumentError("reference plan harmonics or precision differ"))
    return reference
end

function common_pointing_plan(cfg,reference,requested_cp,requested_order,T)
    recorded=reference.science
    beta=T(recorded["beta_max"])
    kappa=recorded["kappa"]
    order=recorded["beta_order"]
    atol=SV._pointing_wigner_tolerance(Dict("pointing_wigner_atol"=>
        get(cfg["convolution"],"pointing_wigner_atol",recorded["wigner_atol"])))
    isfinite(beta) && beta>0 && Float64(beta)==recorded["beta_max"] ||
        throw(ArgumentError("reference plan beta is invalid for the configured precision"))
    requirements=SV._pointing_wigner_requirements(requested_cp,beta,atol)
    kappa>=max(requested_cp.κ,requirements.kappa) &&
        order>=max(requested_order,requirements.beta_order) ||
        throw(ArgumentError("reference plan does not satisfy the requested numerical orders or tolerance"))
    cp=ConvolutionParams(requested_cp;κ=Int(kappa))
    mp=ScanMomentPlan(kappa=cp.κ,nmax=SV.calc_nmax(cp,cp.lstop),
        beta_order=Int(order),beta_max=beta,precision=T)
    science=copy(recorded)
    science["policy"]="reference_pointing_plan_v1"
    science["reference_run_fingerprint"]=reference.fingerprint
    science["wigner_atol"]=atol
    return cp,mp,science
end

# Shared by planning and execution so precision, HWP and group buffers agree.
function prepare_case_problem(cfg,input_dir;sky_batch_size,group_beams,detector_order,
                              beam_cache_budget=256<<20,sky_cache_budget=2<<30,
                              reference=read_pointing_reference(cfg))
    sky_batch_size>0 || throw(ArgumentError("sky_batch_size must be positive"))
    sort(detector_order)==collect(eachindex(cfg["detector"])) || throw(ArgumentError("detector order must be a permutation"))
    h,c=cfg["harmonics"],cfg["convolution"];dets=cfg["detector"];ndet=length(dets)
    T=c["precision"]=="Float64" ? Float64 : c["precision"]=="Float32" ? Float32 :
        throw(ArgumentError("precision must be Float32 or Float64"))
    isfinite(c["rcond"]) && 0<=c["rcond"]<1 || throw(ArgumentError("invalid reciprocal-condition threshold"))
    ndet>0 || throw(ArgumentError("at least one detector is required"))
    use_hwp=hwp_enabled(cfg)
    method=SV._convolution_method(cfg)
    method===:local_signal && check_local_signal_config(cfg)
    pointing_errors=SV._on_the_fly_pointing_errors(cfg)
    gain_errors=SV._on_the_fly_gain_errors(cfg)
    polarization_angles=SV._on_the_fly_polarization_angles(cfg)
    gain_delta=SV._gain_delta_output(cfg)
    gain_channels=any(SV._gain_has_difference,gain_errors) ? 2 : (gain_delta || any(!isnothing,gain_errors)) ? 1 : 0
    pointing_error_max=maximum(SV._pointing_error_extent,pointing_errors;init=0.0)
    weights=Float64[d["weight"] for d in dets]
    all(w->isfinite(w)&&w>0,weights) || throw(ArgumentError("detector weights must be positive and finite"))
    bank=H5SkyBank(joinpath(input_dir,"sky_alm.h5"),h["lmax"];coordinates=h["coordinates"])
    sky_cache=PackedSkyCache(bank;precision=T,budget=sky_cache_budget)
    observations=[observation(cfg,d) for d in dets]
    beam_bank=H5BeamBank(joinpath(input_dir,"beam_alm.h5"),h["lmax"])
    nsky=bank.nsky
    batch_size=min(nsky,sky_batch_size)
    requested_kappa,requested_order=SV._pointing_requested_orders(c)
    cp=ConvolutionParams(nside_output=h["nside"],lstart=0,lstop=h["lmax"],lmax=h["lmax"],numofsky=batch_size,numofbeam=1,bnmax=h["bnmax"],κ=requested_kappa,HWP=use_hwp,HWP_rpm=use_hwp ? Float64(cfg["hwp"]["angular_speed_radpsec"])*60/(2pi) : nothing)
    beam_indices=Int[get(det,"beam_index",d) for (d,det) in enumerate(dets)]
    all(i->1<=i<=beam_bank.nbeam,beam_indices) || throw(ArgumentError("invalid beam index"))
    beam_keys=collect(zip(beam_indices,polarization_angles))
    groups=detector_groups(detector_order,beam_keys,group_beams)
    mode_limit=use_hwp ? (cfg["scan"]["hwp"]=="ideal" ? 3 : 5) : 1
    moment_channels=max(1,gain_channels)
    # Without seeds, map i belongs to sky i in both methods.
    maps=method===:local_signal ? output_maps(nsky,only(pointing_errors),SV._pointing_error_realizations(cfg)) : nothing
    nmaps=maps===nothing ? nsky : length(maps)
    group_moment_buffers=any(g->length(g)>1,groups) ? mode_limit*moment_channels : 0
    moment_buffers=mode_limit*moment_channels+group_moment_buffers
    physical_cp=cp
    beam_cache=PreparedBeamCache(beam_bank,physical_cp,cfg;precision=T,budget=beam_cache_budget)
    first_beam=get_beam!(beam_cache,first(beam_keys))
    requested_cp=SV._geometry_params(physical_cp,first_beam)
    # Memory-model inputs of the local-signal method; it keeps no moments.
    local_orders=method===:local_signal ? [group.n for group in SV._local_signal_groups(first_beam)] : nothing
    maps_per_sky=method===:local_signal && nsky==1 ? nmaps : 1
    method===:local_signal && (moment_buffers=0)
    mp=SV._pointing_scan_plan(requested_cp,pointing_error_max;beta_order=requested_order,precision=T)
    cp=requested_cp
    pointing_atol=nothing
    pointing_reservation=nothing
    reference_science=nothing
    if reference!==nothing
        cp,mp,reference_science=common_pointing_plan(cfg,reference,requested_cp,requested_order,T)
    elseif pointing_error_max>0 || c["kappa"]=="auto" || c["beta_order"]=="auto"
        pointing_atol=SV._pointing_wigner_tolerance(c)
        cp,mp=SV._pointing_accuracy_plan(requested_cp,requested_order,mp.beta_max,pointing_atol;precision=T)
        pointing_error_max>0 && (pointing_reservation=SV._pointing_reservation(cp,mp,pointing_atol))
    end
    (;h,c,dets,ndet,T,use_hwp,weights,bank,sky_cache,observations,beam_bank,nsky,batch_size,physical_cp,beam_indices,beam_keys,polarization_angles,groups,mode_limit,group_moment_buffers,moment_buffers,beam_cache,cp,mp,pointing_errors,gain_errors,gain_delta,gain_channels,pointing_error_max,requested_cp,requested_order,pointing_atol,pointing_reservation,reference,reference_science,method,maps,nmaps,local_orders,maps_per_sky)
end

function pointing_fingerprint_settings(;selection,coverage_block,chunk_capacity,l_tile,batch_size,
        detector_order,workspace_limit,group_beams,T,group_moment_buffers,pointing_reservation=nothing,reference_science=nothing)
    settings=Dict("selection"=>String(selection),"coverage_block"=>coverage_block,"chunk_capacity"=>chunk_capacity,
        "l_tile"=>l_tile,"sky_batch_size"=>batch_size,"detector_order"=>detector_order,
        "workspace_limit"=>workspace_limit,"group_beams"=>group_beams,"moment_batch_layout"=>"fused.v1",
        "cuda_version"=>string(pkgversion(CUDA)),"falcons_version"=>string(pkgversion(Falcons)))
    if T===Float32 && group_moment_buffers>0;settings["group_moment_accumulation"]="Float64.v1";end
    pointing_reservation===nothing || (settings["pointing_reservation"]=pointing_reservation)
    reference_science===nothing || (settings["pointing_reference_science"]=reference_science)
    settings
end
