using CUDA,Falcons,Scanvolver,Healpix,Test,TOML,LinearAlgebra
include("falcons_adapter.jl");include("gpu_geometry.jl");include("gpu_moments.jl")
using .FalconsDeviceAdapter,.GPUPointingGeometry,.GPURawMoments
const SV=Scanvolver
outdir=only(ARGS);mkpath(outdir)
ispath(joinpath(outdir,"moments_summary.toml")) && error("refusing overwrite")
assert_pinned_environment();CUDA.device!(0);CUDA.allowscalar(false)
cp=ConvolutionParams(nside_output=32,lstart=0,lstop=64,lmax=64,numofsky=1,numofbeam=1,bnmax=4,κ=8)
mp=automatic_scan_plan(cp;beta_order=8,precision=Float64)
scan,inst=satellite_preset(:LiteBIRD)
det=DetectorInfo(name="test",sampling_rate_hz=1.0,quat=detector_quat(deg2rad(4.0),0.0))
obs=Observation(scan,inst,det;start_time_s=0.0,duration_s=86400.0)
pt,_=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
buffer=build_ring_scan_buffer(cp,pt[2,:],pt[1,:],pt[3,:])
dp=DevicePlan(obs);grid=PixelGrid(32)
summary=Dict{String,Any}()
@testset "device raw moments and chunk invariance" begin
    for ring in (42,64)
        geo=ring_geometry(cp,ring);pixels=geo.first_pixel:(geo.first_pixel+geo.pixel_count-1)
        active,angles=make_ring_angles(cp,geo,buffer)
        @test active!==nothing
        positions=Int.(Array(active.positions));hits=[a.num for a in angles]
        device_ref=scan_moments_gpu(mp,angles;method=:gemm)
        expected=zeros(ComplexF64,2,mp.beta_order,2mp.kappa+1,2mp.nmax+1,length(pixels))
        expected[:,:,:,:,positions]=Array(device_ref).*reshape(hits,1,1,1,1,:)
        expected_hits=zeros(Int,length(pixels));expected_hits[positions]=hits
        e2=zeros(ComplexF64,length(pixels));e4=copy(e2)
        e2[positions]=[sum(cis(2v) for v in a.ψ) for a in angles]
        e4[positions]=[sum(cis(4v) for v in a.ψ) for a in angles]
        baseline=nothing
        for (label,ranges,method) in (
            ("whole",[1:obs.n_samples],:gemm),
            ("six",[((i-1)*obs.n_samples÷6+1):(i*obs.n_samples÷6) for i in 1:6],:gemm),
            ("uneven",[1:1,2:3,4:101,102:9000,9001:obs.n_samples],:auto),
            ("direct",[1:obs.n_samples],:direct))
            state=RawMomentState(mp,pixels)
            try
                for range in ranges
                    chunk=geometry_chunk(dp,grid,range)
                    try
                        add_chunk!(state,chunk;method=method)
                    finally
                        free_chunk!(chunk)
                    end
                end
                actual=Array(state.sums);actual_hits=Array(state.hits)
                scale=reshape(max.(expected_hits,1),1,1,1,1,:)
                err=maximum(abs.(actual.-expected)./scale)
                @test actual_hits==expected_hits
                @test err<=1e-12
                @test maximum(abs.(Array(state.psi2).-e2)./max.(expected_hits,1))<=1e-12
                @test maximum(abs.(Array(state.psi4).-e4)./max.(expected_hits,1))<=1e-12
                if baseline===nothing
                    baseline=actual
                else
                    @test maximum(abs.(actual.-baseline)./scale)<=1e-12
                end
                summary["ring$(ring)_$(label)"]=err
            finally
                free!(state)
            end
        end
        CUDA.unsafe_free!(device_ref);CUDA.unsafe_free!(active.positions)
    end
    # Tight workspace forces the bounded direct method and must not alter counts.
    state=RawMomentState(mp,1:12288)
    chunk=geometry_chunk(dp,grid,1:1)
    try
        result=add_chunk!(state,chunk;workspace_limit=0)
        @test result.method==:direct
        @test sum(Array(state.hits))==1
        before=Array(state.sums)
        @test_throws ArgumentError add_chunk!(state,chunk;method=:gemm,workspace_limit=0)
        @test Array(state.sums)==before
        @test sum(Array(state.hits))==1
    finally
        free!(state);free_chunk!(chunk)
    end
    @test_throws ArgumentError add_chunk!(state,chunk)
end
summary["status"]="passed"
open(joinpath(outdir,"moments_summary.toml"),"w") do io;TOML.print(io,summary);end
close!(dp);close!(grid)
