using Scanvolver, Falcons, CUDA, HDF5, Test, LinearAlgebra, TOML

const SV = Scanvolver
const EXT = Base.get_extension(Scanvolver, :ScanvolverFalconsExt)
const Geometry = EXT.GPUPointingGeometry
const Blocks = EXT.GPUTimeBlocks
const Adapter = EXT.FalconsDeviceAdapter
const OnTheFly = EXT.GPUOnTheFly
include("../../test/wigner_tod_reference.jl")
CUDA.device!(0)
CUDA.allowscalar(false)

root = isempty(ARGS) ? mktempdir(; prefix="scanvolver_pointing_systematics_", cleanup=false) : abspath(only(ARGS))
isempty(ARGS) || (ispath(root) && error("refusing to overwrite $root"); mkpath(root))
inputs = joinpath(root, "inputs")
mkpath(inputs)
const LMAX = 4
const NCOEFF = (LMAX + 1) * (LMAX + 2) ÷ 2

function test_harmonics(seed)
    a = zeros(ComplexF64, 3, NCOEFF)
    for m in 0:LMAX, l in m:LMAX, spin in 1:3
        spin > 1 && l < 2 && continue
        j = SV._packed_alm_index(l, m, LMAX)
        a[spin,j] = complex(sin(seed+0.2l+0.3m+0.4spin),
            m==0 ? 0.0 : cos(seed-0.2l+0.3m-0.4spin))/(l+1)^2
    end
    return a
end

raw_sky = test_harmonics(0.2)
raw_beam = test_harmonics(0.6)
h5open(joinpath(inputs, "sky_alm.h5"), "w") do f
    f["alm_teb"] = reshape(permutedims(raw_sky), NCOEFF, 3, 1)
    HDF5.attributes(f)["coordinates"] = "Ecliptic"
end
h5open(joinpath(inputs, "beam_alm.h5"), "w") do f
    f["blm_teb"] = reshape(permutedims(raw_beam), NCOEFF, 3, 1)
end

function config(hwp)
    return Dict{String,Any}(
        "scan"=>Dict{String,Any}("mode"=>"interpolated", "delta_time_s"=>30.0,
            "preset"=>"LiteBIRD", "hwp"=>hwp ? "ideal" : "none",
            "start_time_simulation_s"=>0.0, "output_coordinates"=>"Ecliptic",
            "sampling_rate_hz"=>0.02),
        "harmonics"=>Dict{String,Any}("nside"=>2, "lmax"=>LMAX,
            "bnmax"=>LMAX, "coordinates"=>"Ecliptic"),
        "convolution"=>Dict{String,Any}("precision"=>"Float64", "kappa"=>2LMAX,
            "beta_order"=>24, "rcond"=>0.001),
        "detector"=>[Dict{String,Any}("name"=>"check", "focal_theta_deg"=>1.0,
            "focal_phi_deg"=>7.0, "orientation_deg"=>13.0, "pol_angle_rad"=>0.0,
            "weight"=>1.0, "start_time_s"=>0.0, "duration_s"=>86400.0, "beam_index"=>1)],
        "hwp"=>Dict{String,Any}("angular_speed_radpsec"=>0.47, "start_angle_rad"=>0.19),
        "systematics"=>Dict("pointing_error"=>Dict{String,Any}(
            "dx_rad"=>0.002, "dy_rad"=>-0.001, "sigma_x_rad"=>0.004,
            "sigma_y_rad"=>0.003, "seed"=>42)),
    )
end

const controls = (;band_rings=3, coverage_block=16, chunk_capacity=128,
    l_tile=4, sky_batch_size=1, workspace_limit=64<<20, device_budget_bytes=1<<30)

function host_geometry(plan, grid, indices; error=nothing, beta_limit=Inf, sparse=false)
    chunk = sparse ? Blocks.geometry_blocks(plan, grid, indices, 16; pointing_error=error, beta_limit) :
        Geometry.geometry_chunk(plan, grid, indices; pointing_error=error, beta_limit)
    try
        return map(Array, chunk)
    finally
        Geometry.free_chunk!(chunk)
    end
end

function sample_offsets_kernel!(output,error,first_sample)
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    if i<=size(output,2)
        dx,dy=SV._pointing_sample_offset(error,first_sample+i-1)
        output[1,i]=dx;output[2,i]=dy
    end
    return nothing
end

function device_offsets(error,n;first_sample=1)
    out=CUDA.zeros(Float64,2,n)
    try
        @cuda threads=256 blocks=cld(n,256) sample_offsets_kernel!(out,error,first_sample)
        return Array(out)
    finally
        CUDA.unsafe_free!(out)
    end
end

function orientation_probe!(output,q,theta,phi,error)
    a,b,g=Geometry.relative_zyz(q,theta,phi,error,1)
    output[1]=a;output[2]=b;output[3]=g
    return nothing
end

@testset "GPU Philox stream and absolute detector axes" begin
    cfg=config(false)
    error=only(SV._on_the_fly_pointing_errors(cfg))
    n=40_000
    values=device_offsets(error,n)
    host=[SV._pointing_sample_offset(error,i) for i in 1:n]
    @test values[1,:] ≈ getindex.(host,1) atol=2e-15 rtol=1e-13
    @test values[2,:] ≈ getindex.(host,2) atol=2e-15 rtol=1e-13
    @test abs(sum(values[1,:])/n-error.dx)<0.0001
    @test abs(sum(values[2,:])/n-error.dy)<0.0001
    @test sqrt(sum(abs2,values[1,:].-error.dx)/n) ≈ error.sigma_x rtol=0.02
    @test sqrt(sum(abs2,values[2,:].-error.dy)/n) ≈ error.sigma_y rtol=0.02
    @test abs(sum((values[1,:].-error.dx).*(values[2,:].-error.dy))/n) <
        0.02*error.sigma_x*error.sigma_y
    @test maximum(hypot.(values[1,:],values[2,:])) <= SV._pointing_error_extent(error)
    part=deepcopy(cfg);part["detector"][1]["start_time_s"]=400/cfg["scan"]["sampling_rate_hz"]
    later=only(SV._on_the_fly_pointing_errors(part))
    @test device_offsets(later,128)==values[:,401:528]
    @test device_offsets(later,128)!=values[:,1:128]
    # psi=0: Scanvolver +x increases theta; +y increases phi at the equator.
    theta,phi=pi/2,0.7
    q=Falcons.quat_rotation_z(phi)*Falcons.quat_rotation_y(theta)*Falcons.quat_rotation_z(pi/2)
    direction=[0.0,0.0,1.0];center=SV.Rzyz(phi,theta,0.0);delta=0.03
    _,_,psi=Falcons.compute_pointing_and_orientation(q)
    @test abs(SV.wrap_pm_pi(psi))<1e-14
    for (dx,dy) in ((delta,0.0),(0.0,delta))
        fixed=deepcopy(cfg)
        fixed["systematics"]["pointing_error"]=Dict("dx_rad"=>dx,"dy_rad"=>dy)
        model=only(SV._on_the_fly_pointing_errors(fixed))
        a,b,g=Geometry.relative_zyz(q,theta,phi,model,1)
        expected=SV.Rzyz(phi+dy,theta+dx,0.0)*direction
        @test center*SV.Rzyz(a,b,g)*direction ≈ expected atol=2e-14
        out=CUDA.zeros(Float64,3)
        try
            @cuda threads=1 blocks=1 orientation_probe!(out,q,theta,phi,model)
            a,b,g=Array(out)
            @test center*SV.Rzyz(a,b,g)*direction ≈ expected atol=2e-14
        finally
            CUDA.unsafe_free!(out)
        end
    end
end

@testset "GPU sample geometry, sparse batches and domain" begin
    cfg = config(true)
    error = only(SV._on_the_fly_pointing_errors(cfg))
    obs = OnTheFly.observation(cfg, only(cfg["detector"]))
    pointings, eta = get_pointings(obs; detector_idx=1, output_coordinate_system=Ecliptic)
    grid = Geometry.PixelGrid(2)
    plan = Adapter.DevicePlan(obs; max_chunk_samples=64)
    try
        nominal = host_geometry(plan, grid, 1:64)
        cp = ConvolutionParams(nside_output=2)
        limit = SV._pointing_beta_max(cp, SV._pointing_error_extent(error); precision=Float64)
        perturbed = host_geometry(plan, grid, 1:64; error, beta_limit=limit)
        @test perturbed.pixel == nominal.pixel
        @test perturbed.psi == nominal.psi
        @test perturbed.eta == nominal.eta
        @test maximum(perturbed.beta) <= limit
        sparse = host_geometry(plan, grid, Int32[2,4]; error, beta_limit=limit, sparse=true)
        subset = vcat(collect(17:32), collect(49:64))
        @test all(sparse[field] == perturbed[field][subset] for field in keys(perturbed))
        late = host_geometry(plan, grid, 17:32; error, beta_limit=limit)
        @test all(late[field] == perturbed[field][17:32] for field in keys(perturbed))
        @test_throws ErrorException host_geometry(plan, grid, 1:64; error, beta_limit=0.0)
        # Independent CPU Falcon pointings and the scan-buffer optical rotation.
        for i in 1:64
            dx, dy = SV._pointing_sample_offset(error, i)
            theta, phi = SV.pix2angRing(cp.resol, nominal.pixel[i])
            center = SV.Rzyz(phi, theta, 0.0)
            actual = center * SV.Rzyz(perturbed.alpha[i], perturbed.beta[i], perturbed.gamma[i])
            expected = SV.Rzyz(pointings[2,i], pointings[1,i], pointings[3,i]) *
                SV._pointing_offset_rotation(dx,dy)
            @test actual ≈ expected atol=2e-12
        end
        # Fixed offsets exercise the no-RNG specialization.
        fixed_cfg = config(false)
        fixed_cfg["systematics"]["pointing_error"]["sigma_x_rad"] = 0.0
        fixed_cfg["systematics"]["pointing_error"]["sigma_y_rad"] = 0.0
        fixed = only(SV._on_the_fly_pointing_errors(fixed_cfg))
        constant = host_geometry(plan, grid, 1:64; error=fixed)
        @test constant.pixel == nominal.pixel && constant.psi == nominal.psi
        @test maximum(abs,constant.beta-nominal.beta) > 1e-5
    finally
        Adapter.close!(plan)
        Geometry.close!(grid)
    end
end

function reference_map(cfg, target)
    hwp = cfg["scan"]["hwp"] != "none"
    obs = OnTheFly.observation(cfg, only(cfg["detector"]))
    p, eta = get_pointings(obs; detector_idx=1, output_coordinate_system=Ecliptic)
    model = only(SV._on_the_fly_pointing_errors(cfg))
    offsets = [SV._pointing_sample_offset(model, i) for i in 1:obs.n_samples]
    error = PointingError(getindex.(offsets, 1), getindex.(offsets, 2))
    cp = ConvolutionParams(nside_output=2, lmax=LMAX, lstop=LMAX, bnmax=LMAX, κ=2LMAX,
        HWP=hwp, HWP_rpm=hwp ? cfg["hwp"]["angular_speed_radpsec"]*60/(2pi) : nothing)
    hwp_args = hwp ? (; hwp_angle=eta) : (;)
    scan = build_pointing_error_scan_buffer(cp, error, p[2,:], p[1,:], p[3,:]; hwp_args...)
    precision = cfg["convolution"]["precision"] == "Float32" ? Float32 : Float64
    sky = prepare_alm(cp, raw_sky; precision)
    beam = hwp ? prepare_hwp_blm(cp, raw_beam; precision) : prepare_blm(cp, raw_beam; precision)
    convolve_to_hdf5(cp, scan.buffer, sky, beam; output_path=target,
        pointing_error=scan.pointing_error, beta_order=24, l_tile=4, rcond=0.001, map_precision=Float64)
    return h5open(f -> read(f["map"])[:,:,1,:], target, "r")
end

function compare_maps(actual, reference; atol=2e-10)
    @test isfinite.(actual) == isfinite.(reference)
    mask = isfinite.(reference)
    @test any(mask)
    @test actual[mask] ≈ reference[mask] atol=atol rtol=1e-9
    maximum(abs, actual[mask] - reference[mask])
end

@testset "On-the-fly systematics maps versus buffered reference" begin
    for hwp in (false,true)
        cfg = config(hwp)
        key = hwp ? "ideal" : "none"
        reference = reference_map(cfg, joinpath(root,key*"_reference.h5"))
        planned = plan_pointing_convolution(cfg,inputs;controls...)
        @test planned.metadata["pointing_error_bound_rad"] > 0
        @test planned.metadata["beta_max"] > automatic_beta_max(2;precision=Float64)
        target = joinpath(root,key)
        summary = convolve_pointing_to_hdf5(cfg,inputs,target;planned.options...,reclaim_per_band=false)
        actual = read_pointing_hdf5(joinpath(target,"maps.h5"))
        @test summary["complete"]
        science=summary["pointing_science"]
        @test science["observed_beta_max"] <= summary["beta_max"] <= planned.metadata["beta_max"]
        @test summary["beta_max"] < planned.metadata["beta_max"]
        @test science["kappa"] <= planned.metadata["pointing_reservation"]["kappa_cap"]
        @test science["beta_order"] <= planned.metadata["pointing_reservation"]["beta_order_cap"]
        @test sum(actual.hits) == 1728
        @test all(==(1),actual.block_hits_verified)
        @test summary["counts"]["selected_hits"] == 1728
        @test summary["pointing_error"]["rng"] == SV._POINTING_JITTER_RNG
        @test summary["pointing_error"]["counter_origin_s"]==cfg["scan"]["start_time_simulation_s"]
        @test haskey(summary["pointing_error"],"offset_bound_rad")
        @test readdir(inputs) == ["beam_alm.h5","sky_alm.h5"]
        h5open(joinpath(target,"maps.h5"), "r") do f
            @test read(HDF5.attributes(f)["pointing_error_model"]) == "detector_frame_rigid_rotation"
            @test TOML.parse(read(HDF5.attributes(f)["provenance_toml"]))["config"] == cfg
            @test EXT.PointingCheckpoints.read_pointing_science(f) == science
            @test SV._read_pointing_error_run_metadata(f)==summary["pointing_error"]
        end
        println("maximum map difference against reference ($key): ", compare_maps(actual.map,reference))
        if !hwp
            full = joinpath(root,"full")
            convolve_pointing_to_hdf5(cfg,inputs,full;controls...,chunk_capacity=256,
                selection=:full,reclaim_per_band=false)
            other = read_pointing_hdf5(joinpath(full,"maps.h5"))
            @test actual.hits == other.hits
            @test actual.weight_sum == other.weight_sum
            println("maximum map difference across selection and chunks: ",compare_maps(other.map,actual.map))
            restart = joinpath(root,"resume")
            partial = convolve_pointing_to_hdf5(cfg,inputs,restart;planned.options...,
                band_limit=1,reclaim_per_band=false)
            @test !partial["complete"]
            @test partial["completed_blocks"] == 1
            prefix = read_pointing_hdf5(joinpath(restart,"maps.h5"); require_complete=false)
            wrong = deepcopy(cfg)
            wrong["systematics"]["pointing_error"]["seed"] += 1
            @test_throws ArgumentError plan_pointing_convolution(wrong,inputs;
                resume_from=restart,device_budget_bytes=1<<30)
            resumed_plan = plan_pointing_convolution(cfg,inputs;resume_from=restart,device_budget_bytes=1<<30)
            resumed = convolve_pointing_to_hdf5(cfg,inputs,restart;resumed_plan.options...,reclaim_per_band=false)
            @test resumed["complete"]
            @test resumed["pointing_science"] == science
            @test resumed_plan.metadata["pointing_science"] == science
            finished = read_pointing_hdf5(joinpath(restart,"maps.h5"))
            @test actual.hits == finished.hits
            committed = prefix.committed_pixels
            @test isequal(prefix.map[committed,:,:],finished.map[committed,:,:])
            compare_maps(finished.map,actual.map)
        end
    end
end

@testset "Auto orders from measured perturbed beta" begin
    cfg=config(false)
    cfg["convolution"]["kappa"]="auto"
    cfg["convolution"]["beta_order"]="auto"
    cfg["convolution"]["pointing_wigner_atol"]=1e-6
    # Use a deliberately large fixture so that the sampled local beta
    # exceeds the nominal pixel bound independently of small RNG changes.
    cfg["systematics"]["pointing_error"]["dx_rad"]=0.1
    cfg["systematics"]["pointing_error"]["sigma_x_rad"]=0.08
    cfg["systematics"]["pointing_error"]["sigma_y_rad"]=0.06
    model=only(SV._on_the_fly_pointing_errors(cfg))
    obs=OnTheFly.observation(cfg,only(cfg["detector"]))
    p,_=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
    cp=ConvolutionParams(nside_output=2,lmax=LMAX,lstop=LMAX,bnmax=LMAX)
    max_beta=0.0
    for i in 1:obs.n_samples
        pixel=SV.ang2pixRing(cp.resol,p[1,i],p[2,i])
        theta,phi=SV.pix2angRing(cp.resol,pixel)
        dx,dy=SV._pointing_sample_offset(model,i)
        residual=transpose(SV.Rzyz(phi,theta,0.0))*SV.Rzyz(p[2,i],p[1,i],p[3,i])*
            SV._pointing_offset_rotation(dx,dy)
        _,beta,_=SV.euler_zyz_from_R(residual)
        max_beta=max(max_beta,beta)
    end
    reference=reference_map(cfg,joinpath(root,"auto_reference.h5"))
    planned=plan_pointing_convolution(cfg,inputs;controls...)
    target=joinpath(root,"auto")
    summary=convolve_pointing_to_hdf5(cfg,inputs,target;planned.options...,reclaim_per_band=false)
    science=summary["pointing_science"]
    @test summary["complete"]
    @test science["observed_beta_max"] ≈ max_beta atol=2e-12
    @test science["observed_beta_max"]>automatic_beta_max(2;precision=Float64)
    @test science["observed_beta_max"]<=science["beta_max"]<science["beta_max_bound"]
    @test science["kappa_requested"]==0 && science["beta_order_requested"]==1
    @test science["kappa"]>0 && science["beta_order"]>1
    @test sum(read_pointing_hdf5(joinpath(target,"maps.h5")).hits)==obs.n_samples
    actual=read_pointing_hdf5(joinpath(target,"maps.h5"))
    println("measured science settings: ",science)
    println("maximum auto-order map difference against full-band reference: ",compare_maps(actual.map,reference;atol=3e-6))
end

@testset "Float32 pointing systematics" begin
    cfg = config(true)
    cfg["convolution"]["precision"] = "Float32"
    reference = reference_map(cfg, joinpath(root,"float32_reference.h5"))
    target = joinpath(root,"float32")
    summary = convolve_pointing_to_hdf5(cfg,inputs,target;controls...,reclaim_per_band=false)
    @test summary["complete"]
    actual = read_pointing_hdf5(joinpath(target,"maps.h5"))
    @test sum(actual.hits) == 1728
    println("maximum Float32 map difference against reference: ",compare_maps(actual.map,reference;atol=3e-5))
    double=read_pointing_hdf5(joinpath(root,"ideal","maps.h5"))
    mask=isfinite.(double.map)
    @test isfinite.(actual.map)==mask && any(mask)
    error=maximum(abs,actual.map[mask]-double.map[mask])
    @test error<1e-5
    println("maximum Float32 versus Float64 map difference: ",error)
end

@testset "Detector-specific offsets, shared beams and GPU workers" begin
    cfg = config(true)
    second = deepcopy(only(cfg["detector"]))
    second["name"] = "other"
    second["orientation_deg"] = 41.0
    second["pointing_error"] = Dict("dx_rad"=>-0.02, "dy_rad"=>0.012,
        "sigma_x_rad"=>0.002, "sigma_y_rad"=>0.003,"seed"=>17)
    push!(cfg["detector"],second)
    grouped = joinpath(root,"grouped")
    individual = joinpath(root,"individual")
    convolve_pointing_to_hdf5(cfg,inputs,grouped;controls...,group_beams=true,reclaim_per_band=false)
    convolve_pointing_to_hdf5(cfg,inputs,individual;controls...,group_beams=false,reclaim_per_band=false)
    x = read_pointing_hdf5(joinpath(grouped,"maps.h5"))
    y = read_pointing_hdf5(joinpath(individual,"maps.h5"))
    @test x.hits == y.hits
    @test sum(x.hits) == 3456
    @test x.weight_sum == y.weight_sum
    println("maximum grouped versus individual map difference: ",compare_maps(x.map,y.map))
    reordered=joinpath(root,"reordered")
    convolve_pointing_to_hdf5(cfg,inputs,reordered;controls...,group_beams=true,detector_order=[2,1],reclaim_per_band=false)
    reversed=read_pointing_hdf5(joinpath(reordered,"maps.h5"))
    @test reversed.hits==x.hits && reversed.weight_sum==x.weight_sum
    compare_maps(reversed.map,x.map)
    changed=deepcopy(cfg);changed["detector"][2]["pointing_error"]["seed"]+=1
    changed_dir=joinpath(root,"changed_seed")
    convolve_pointing_to_hdf5(changed,inputs,changed_dir;controls...,reclaim_per_band=false)
    changed_map=read_pointing_hdf5(joinpath(changed_dir,"maps.h5"))
    @test changed_map.hits==x.hits && changed_map.weight_sum==x.weight_sum
    mask=isfinite.(x.map)
    @test maximum(abs,changed_map.map[mask]-x.map[mask])>1e-8
    if length(CUDA.devices())>=2
        parallel = joinpath(root,"parallel")
        planned = plan_pointing_convolution(cfg,inputs;controls...,devices=[0,1])
        summary = convolve_pointing_to_hdf5(cfg,inputs,parallel;planned.options...,reclaim_per_band=false)
        @test summary["complete"]
        @test summary["pointing_error"]["rng"] == SV._POINTING_JITTER_RNG
        @test summary["pointing_science"]["beta_max"] ==
            EXT.PointingCheckpoints.read_checkpoint_plan(joinpath(grouped,"maps.h5")).science["beta_max"]
        z = read_pointing_hdf5(joinpath(parallel,"maps.h5"))
        @test x.hits == z.hits
        @test x.weight_sum == z.weight_sum
        println("maximum one versus two GPU map difference: ",compare_maps(x.map,z.map))
    else
        @test_skip "two CUDA devices required"
    end
end

# Direct finite Wigner-sum TOD for both physical analyzers, followed by
# an independent real least-squares solve against their nominal angles.
function pair_direct_reference(cfg, mode)
    obs=OnTheFly.observation(cfg,only(cfg["detector"]))
    p,eta=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
    model=only(SV._on_the_fly_pointing_errors(cfg))
    actual_phi=similar(eta);actual_theta=similar(eta);actual_psi=similar(eta)
    for i in eachindex(eta)
        dx,dy=SV._pointing_sample_offset(model,i)
        rotation=SV.Rzyz(p[2,i],p[1,i],p[3,i])*pointing_test_rotation(dx,dy)
        actual_phi[i],actual_theta[i],actual_psi[i]=SV.euler_zyz_from_R(rotation)
    end
    plus=copy(raw_beam)
    if mode==:upair
        plus[2,:].=-raw_beam[3,:]
        plus[3,:].=raw_beam[2,:]
    end
    minus=copy(plus);minus[2:3,:].*=-1
    cp=ConvolutionParams(nside_output=2,lmax=LMAX,lstop=LMAX,bnmax=LMAX,κ=2LMAX,
        numofbeam=2,HWP=true,HWP_rpm=cfg["hwp"]["angular_speed_radpsec"]*60/(2pi))
    matrix(rows)=Float64[rows[r][c] for r in 1:4,c in 1:4]
    harmonic(key)=(amplitude=matrix(cfg["hwp"][key]["amplitude"]),phase=matrix(cfg["hwp"][key]["phase"]))
    beam=prepare_hwp_blm(cp,[plus,minus];lowell_hwp=:full_sum,
        mueller_0f=matrix(cfg["hwp"]["mueller_0f"]), mueller_2f=harmonic("mueller_2f"),
        mueller_4f=harmonic("mueller_4f"))
    tod=hwp_test_direct_tod(cp,raw_sky,beam,actual_phi,actual_theta,actual_psi,eta)
    @test maximum(abs,imag.(tod))<1e-12
    pixels=[SV.ang2pixRing(cp.resol,p[1,i],p[2,i]) for i in eachindex(eta)]
    offsets=mode==:qpair ? (0.0,pi/2) : (pi/4,3pi/4)
    reference=fill(NaN,cp.resol.numOfPixels,3,1)
    for pixel in unique(pixels)
        ids=findall(==(pixel),pixels)
        chi=2 .* p[3,ids] .+ 4 .* eta[ids]
        angles=vcat(chi.-2offsets[1],chi.-2offsets[2])
        h2=sum(cis.(angles))/length(angles);h4=sum(cis.(2 .* angles))/length(angles)
        normal=ComplexF64[1 .5conj(h2) .5h2; .5h2 .25 .25h4; .5conj(h2) .25conj(h4) .25]
        condition=cond(normal)
        isfinite(condition) && inv(condition)>cfg["convolution"]["rcond"] || continue
        design=hcat(ones(length(angles)),cos.(angles),sin.(angles))
        reference[pixel,:,1]=design\vcat(real.(tod[ids,1]),real.(tod[ids,2]))
    end
    return reference
end

@testset "Pointing jitter with nonideal HWP and analyzer pairs" begin
    cfg=config(true);cfg["scan"]["hwp"]="fourier"
    cfg["hwp"]["lowell_hwp"]="full_sum"
    cfg["hwp"]["mueller_0f"]=[[1.,.02,-.01,0],[.03,.04,.01,0],[-.02,.01,-.02,0],[0,0,0,-.9]]
    cfg["hwp"]["mueller_2f"]=Dict("amplitude"=>fill(fill(.03,4),4),"phase"=>fill(fill(.2,4),4))
    cfg["hwp"]["mueller_4f"]=Dict("amplitude"=>fill(fill(.08,4),4),"phase"=>fill(fill(.7,4),4))
    for mode in (:qpair,:upair)
        cfg["convolution"]["detector_pair"]=String(mode)
        reference=pair_direct_reference(cfg,mode)
        target=joinpath(root,"fourier_"*String(mode))
        summary=convolve_pointing_to_hdf5(cfg,inputs,target;controls...,reclaim_per_band=false)
        actual=read_pointing_hdf5(joinpath(target,"maps.h5"))
        @test summary["complete"]
        @test sum(actual.hits)==1728
        @test sum(actual.weight_sum)==2*1728
        println("maximum direct Wigner map difference (fourier $mode): ",compare_maps(actual.map,reference))
    end
end

@testset "Fixed-only pointing error provenance" begin
    cfg=config(false)
    cfg["systematics"]["pointing_error"]=Dict("dx_rad"=>0.002)
    target=joinpath(root,"fixed_only")
    summary=convolve_pointing_to_hdf5(cfg,inputs,target;controls...,reclaim_per_band=false)
    @test summary["complete"]
    @test summary["pointing_error"]["rng"]=="none"
    @test summary["pointing_error"]["offset_bound_rad"]==0.002
    h5open(joinpath(target,"maps.h5")) do f
        @test SV._read_pointing_error_run_metadata(f)==summary["pointing_error"]
        @test !haskey(HDF5.attributes(f),"pointing_error_counter_origin_s")
    end
end

println("validation output: ", root)
