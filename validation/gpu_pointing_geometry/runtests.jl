using CUDA, Falcons, Scanvolver, Healpix, StaticArrays, LinearAlgebra, HDF5, TOML, Test, Random

include("falcons_adapter.jl")
include("gpu_geometry.jl")
using .FalconsDeviceAdapter, .GPUPointingGeometry

length(ARGS) == 3 || error("usage: runtests.jl CONFIG INPUT_DIR OUTPUT_DIR")
config_path, input_dir, output_dir = ARGS
mkpath(output_dir)
target = joinpath(output_dir, "t4_summary.toml")
ispath(target) && error("refusing to overwrite $target")
assert_pinned_environment()
CUDA.device!(0)
CUDA.allowscalar(false)
cfg = TOML.parsefile(config_path)
const ROT_TOL = 1e-12
const PHASE_TOL = 1e-12
# Canonicalizing beta within eps to 0/pi discards at most eps radians:
# ||R(beta)-R(0)||_F = 2sqrt(2)*sin(beta/2) <= sqrt(2)*eps.
const SINGULAR_ROT_TOL = sqrt(2)*1e-12 + 64eps(Float64)
const SV = Scanvolver
wrap(x) = mod(x + pi, 2pi) - pi
maximum0(v) = isempty(v) ? 0.0 : maximum(v)

function detector(det; rate=cfg["scan"]["sampling_rate_hz"])
    q = detector_quat(deg2rad(det["focal_theta_deg"]), deg2rad(det["focal_phi_deg"]);
                      ψ=deg2rad(det["orientation_deg"]))
    return DetectorInfo(name=det["name"], sampling_rate_hz=Float64(rate), quat=q,
                        pol_angle_rad=Float64(det["pol_angle_rad"]))
end

function observation(det; start=det["start_time_s"], duration=det["duration_s"], delta=nothing, rate=cfg["scan"]["sampling_rate_hz"])
    scan, inst = satellite_preset(Symbol(cfg["scan"]["preset"]))
    return Observation(scan, inst, detector(det; rate=rate); start_time_s=Float64(start),
                       duration_s=Float64(duration), delta_time_s=delta)
end

"Compare every returned sample; CPU pointings are only downloaded/read for validation."
function compare_samples(host, theta, phi, psi, resolution)
    stats = Dict("pixel_mismatches"=>0.0, "psi_error"=>0.0, "beta_error"=>0.0,
                 "alpha_error"=>0.0, "gamma_error"=>0.0, "weighted_phase_error"=>0.0,
                 "rotation_error"=>0.0, "minimum_beta"=>Inf)
    for i in eachindex(theta)
        pixel = ang2pixRing(resolution, theta[i], phi[i])
        stats["pixel_mismatches"] += pixel != host.pixel[i]
        tc, pc = pix2angRing(resolution, pixel)
        a,b,g = SV.split_rotation(pc, tc, phi[i]-pc, theta[i]-tc, psi[i])
        da, dg = abs(wrap(host.alpha[i]-a)), abs(wrap(host.gamma[i]-g))
        stats["alpha_error"] = max(stats["alpha_error"], da)
        stats["gamma_error"] = max(stats["gamma_error"], dg)
        stats["beta_error"] = max(stats["beta_error"], abs(host.beta[i]-b))
        stats["psi_error"] = max(stats["psi_error"], abs(wrap(host.psi[i]-psi[i])))
        stats["weighted_phase_error"] = max(stats["weighted_phase_error"], abs(sin(b))*max(da,dg))
        stats["minimum_beta"] = min(stats["minimum_beta"], b)
        # Independent target from the CPU pointings, not the GPU quaternion matrix.
        expected = transpose(SV.Rzyz(pc,tc,0.0))*SV.Rzyz(phi[i],theta[i],psi[i])
        actual = SV.Rzyz(host.alpha[i],host.beta[i],host.gamma[i])
        stats["rotation_error"] = max(stats["rotation_error"], norm(actual-expected))
    end
    return stats
end

function assert_geometry(stats)
    @test stats["pixel_mismatches"] == 0
    @test stats["psi_error"] <= PHASE_TOL
    @test stats["beta_error"] <= PHASE_TOL
    @test stats["weighted_phase_error"] <= PHASE_TOL
    @test stats["rotation_error"] <= ROT_TOL
end

function host_chunk(chunk)
    return map(Array, chunk)
end

function merge_stats!(total, part)
    for (k,v) in part
        total[k] = k == "minimum_beta" ? min(get(total,k,Inf),v) :
                   k == "pixel_mismatches" ? get(total,k,0.0)+v : max(get(total,k,0.0),v)
    end
end

results = Dict{String,Any}()
grid = PixelGrid(cfg["harmonics"]["nside"])

function check_cached(name, obs, path; chunk_size=1 << 18)
    plan = DevicePlan(obs; max_chunk_samples=chunk_size)
    stats = Dict{String,Float64}()
    try
        h5open(path,"r") do f
            @test length(f["theta"]) == obs.n_samples
            for first in 1:chunk_size:obs.n_samples
                range = first:min(first+chunk_size-1,obs.n_samples)
                chunk = geometry_chunk(plan,grid,range)
                try
                    @test all(x -> x isa CuArray, values(chunk))
                    host = host_chunk(chunk)
                    merge_stats!(stats, compare_samples(host,f["theta"][range],f["phi"][range],f["psi"][range],grid.resolution))
                finally
                    free_chunk!(chunk)
                end
            end
        end
        assert_geometry(stats)
        stats["samples"] = obs.n_samples
        stats["plan_device_bytes"] = sum(sizeof,plan.owned)
        stats["max_chunk_bytes"] = 40min(chunk_size,obs.n_samples)+4
        results[name] = stats
    finally
        close!(plan)
    end
end

function singular_kernel!(out,quats,tc,pc)
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    if i<=length(quats)
        a,b,g=relative_zyz(quats[i],tc,pc)
        out[1,i],out[2,i],out[3,i]=a,b,g
    end
    return nothing
end

suite = @testset "GPU pointing and relative geometry (T3/T4)" begin
    @test pkgversion(CUDA)==v"6.5.1"
    @test pkgversion(Falcons)==v"1.1.0"
    @test Base.get_extension(Falcons,:FalconsCUDAExt)!==nothing
    @testset "exact full T1 streams" begin
        for det in cfg["detector"]
            check_cached("exact_"*det["name"],observation(det),joinpath(input_dir,"pointings_$(det["name"]).h5"))
        end
    end
    @testset "interpolated anchors and chunk boundaries" begin
        for det in cfg["detector"]
            obs=observation(det;start=0.0,duration=cfg["crosscheck"]["duration_s"],delta=cfg["crosscheck"]["delta_time_s"])
            check_cached("interpolated_"*det["name"],obs,joinpath(input_dir,"crosscheck_falcons_interp_$(det["name"]).h5");chunk_size=4093)
        end
        # Noninteger absolute epoch and sampling period, well after mission start.
        obs=observation(cfg["detector"][2];start=1728000.125,duration=3600.0,delta=60.0,rate=5.0)
        cpu,_=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
        plan=DevicePlan(obs)
        stats=Dict{String,Float64}()
        try
            for range in (1:1,2:19,20:4097,4098:obs.n_samples)
                chunk=geometry_chunk(plan,grid,range)
                try
                    merge_stats!(stats,compare_samples(host_chunk(chunk),cpu[1,range],cpu[2,range],cpu[3,range],grid.resolution))
                finally
                    free_chunk!(chunk)
                end
            end
            assert_geometry(stats)
            results["interpolated_noninteger_epoch"]=stats
        finally
            close!(plan)
        end
    end
    @testset "beta near zero and pi, quaternion sign" begin
        tc,pc=0.83,2.37
        aa,gg=1.17,-2.43
        betas=[0.0,1e-14,5e-13,9e-13,1.1e-12,2e-12,1e-8,0.2,
               pi-0.2,pi-1e-8,pi-1.1e-12,pi-9e-13,pi-5e-13,pi]
        quats=[quat_rotation_z(pc)*quat_rotation_y(tc)*quat_rotation_z(aa)*quat_rotation_y(b)*quat_rotation_z(gg)*quat_rotation_z(pi/2) for b in betas]
        append!(quats,-quats)
        dquats=CuArray(quats); out=CUDA.zeros(Float64,3,length(quats))
        try
            @cuda threads=32 singular_kernel!(out,dquats,tc,pc)
            host=Array(out)
            errors=Float64[]
            for i in eachindex(quats)
                b=betas[mod1(i,length(betas))]
                actual=SV.Rzyz(host[1,i],host[2,i],host[3,i])
                push!(errors,norm(actual-SV.Rzyz(aa,b,gg)))
                limit=min(b,pi-b)<1e-12 ? SINGULAR_ROT_TOL : ROT_TOL
                @test errors[end]<=limit
                if b<1e-12
                    @test abs(wrap(host[1,i]+host[3,i]-aa-gg))<=PHASE_TOL
                elseif pi-b<1e-12
                    @test abs(wrap(host[1,i]-host[3,i]-aa+gg))<=PHASE_TOL
                end
            end
            @test norm(host[:,1:length(betas)]-host[:,length(betas)+1:end])<=ROT_TOL
            results["singular_rotation_error"]=maximum(errors)
        finally
            CUDA.unsafe_free!(dquats);CUDA.unsafe_free!(out)
        end
    end
    @testset "pixel boundaries, poles, longitude seam" begin
        boundary=acos(2/3)
        thetas=[0.0,1e-13,boundary-1e-13,boundary,boundary+1e-13,
                pi/2-1e-13,pi/2,pi/2+1e-13,pi-boundary,pi-1e-13,pi]
        seam=pi/(4cfg["harmonics"]["nside"])
        phis=[0.0,1e-13,seam-1e-13,seam,seam+1e-13,pi/2,2pi-1e-13]
        qs=[quat_rotation_z(p)*quat_rotation_y(t)*quat_rotation_z(0.37) for t in thetas for p in phis]
        attitude=RotQuaternion(qs;start_time_s=0.0,sampling_rate_hz=1.0)
        det=DetectorInfo(name="boundaries",sampling_rate_hz=1.0,quat=one(Quaternion{Float64}))
        obs=Observation(attitude,InstrumentInfo(),det;start_time_s=0.0,duration_s=Float64(length(qs)))
        cpu,_=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
        plan=DevicePlan(obs)
        chunk=nothing
        try
            chunk=geometry_chunk(plan,grid,1:obs.n_samples)
            host=host_chunk(chunk)
            mismatch=0
            worst_rotation=0.0
            margin=cfg["tolerance"]["t4_boundary_margin_rad"]
            for i in 1:obs.n_samples
                t,p=cpu[1,i],cpu[2,i]
                expected=ang2pixRing(grid.resolution,t,p)
                mismatch+=expected!=host.pixel[i]
                # Permit different ties ONLY among pixels reached within the
                # configured boundary margin of this known-boundary fixture.
                neighbors=[ang2pixRing(grid.resolution,clamp(t+dt,0.0,pi),mod(p+dp,2pi))
                           for dt in (-margin,0.0,margin) for dp in (-margin,0.0,margin)]
                @test host.pixel[i] in neighbors
                tc,pc=pix2angRing(grid.resolution,host.pixel[i])
                target=transpose(SV.Rzyz(pc,tc,0.0))*SV.Rzyz(p,t,cpu[3,i])
                actual=SV.Rzyz(host.alpha[i],host.beta[i],host.gamma[i])
                worst_rotation=max(worst_rotation,norm(actual-target))
                if norm(actual-target)>ROT_TOL
                    println("boundary diagnostic: ",(i=i,theta=t,phi=p,psi_cpu=cpu[3,i],psi_gpu=host.psi[i],
                        pixel_cpu=expected,pixel_gpu=host.pixel[i],error=norm(actual-target)))
                end
            end
            @test worst_rotation<=ROT_TOL
            results["boundaries"]=Dict("samples"=>obs.n_samples,"pixel_ties_differing"=>mismatch,
                                        "margin_rad"=>margin,"rotation_error"=>worst_rotation)
        finally
            chunk===nothing || free_chunk!(chunk)
            close!(plan)
        end
    end
    @testset "ownership, ranges, repeated use, multi-detector" begin
        scan,inst=satellite_preset(:LiteBIRD)
        dets=detector.(cfg["detector"])
        obs=Observation(scan,inst,dets;start_time_s=0.0,duration_s=32.0)
        cpu,_=get_pointings(obs;detector_idx=:all,output_coordinate_system=Ecliptic)
        plan=DevicePlan(obs;max_chunk_samples=16)
        try
            @test_throws ArgumentError geometry_chunk(plan,grid,0:1)
            @test_throws ArgumentError geometry_chunk(plan,grid,1:0)
            @test_throws ArgumentError geometry_chunk(plan,grid,1:17)
            @test_throws ArgumentError geometry_chunk(plan,grid,33:34)
            @test_throws ArgumentError geometry_chunk(plan,grid,1:2;detector=3)
            for d in 1:2, pass in 1:2
                GC.gc(true)
                chunk=geometry_chunk(plan,grid,9:16;detector=d)
                try
                    assert_geometry(compare_samples(host_chunk(chunk),cpu[1,9:16,d],cpu[2,9:16,d],cpu[3,9:16,d],grid.resolution))
                finally
                    free_chunk!(chunk)
                end
            end
            if length(CUDA.devices())>=2
                CUDA.device!(1)
                @test_throws ArgumentError geometry_chunk(plan,grid,1:2)
                close!(plan)
                @test CUDA.device()==CUDA.CuDevice(1)
                CUDA.device!(0)
            end
        finally
            close!(plan)
            CUDA.device!(0)
        end
        @test_throws ArgumentError geometry_chunk(plan,grid,1:2)
        close!(plan)
        closed_grid=PixelGrid(1)
        close!(closed_grid)
        close!(closed_grid)
        fresh_plan=DevicePlan(obs)
        try
            @test_throws ArgumentError geometry_chunk(fresh_plan,closed_grid,1:2)
        finally
            close!(fresh_plan)
        end
    end
end

results["julia"]=string(VERSION)
results["cuda_jl"]=string(pkgversion(CUDA))
results["falcons"]=string(pkgversion(Falcons))
results["falcons_revision"]=FalconsDeviceAdapter.FALCONS_REV
results["gpu"]=CUDA.name(CUDA.device())
results["rotation_tolerance"]=ROT_TOL
results["singular_rotation_tolerance"]=SINGULAR_ROT_TOL
results["weighted_phase_tolerance"]=PHASE_TOL
results["pixel_grid_device_bytes"]=sizeof(grid.theta)+sizeof(grid.phi)
results["test_counts"]=string(Test.get_test_counts(suite))
results["status"]="passed"
open(target,"w") do io
    TOML.print(io,results)
end
close!(grid)
println("T4 summary: ",target)
