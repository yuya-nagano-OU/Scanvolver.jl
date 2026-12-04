using Scanvolver,Falcons,CUDA,HDF5,TOML,Test
include("falcons_adapter.jl");include("gpu_geometry.jl");include("gpu_moments.jl")
using .FalconsDeviceAdapter,.GPUPointingGeometry,.GPURawMoments
output=only(ARGS);mkpath(output);CUDA.device!(0);CUDA.allowscalar(false)
cp=ConvolutionParams(nside_output=32,lstart=0,lstop=64,lmax=64,numofsky=1,numofbeam=1,bnmax=0,κ=4,HWP=true,HWP_rpm=.63*60)
geo_cp=ConvolutionParams(cp;HWP=false,bnmax=4)
mp=automatic_scan_plan(geo_cp;beta_order=6,precision=Float64)
scan,inst=satellite_preset(:LiteBIRD)
det=DetectorInfo(name="hwp",sampling_rate_hz=1.,quat=detector_quat(deg2rad(4.),0.))
obs=Observation(scan,inst,det;start_time_s=.125,duration_s=86400.,start_time_simulation_s=0.,hwp=IdealHWP(ang_speed_radpsec=2pi*.63,start_angle_rad=.27))
pt,eta=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
buffer=build_ring_scan_buffer(cp,pt[2,:],pt[1,:],pt[3,:];hwp_angle=eta)
geo=ring_geometry(cp,64);active,angles=make_ring_angles(cp,geo,buffer)
positions=Int.(Array(active.positions));hits=[a.num for a in angles]
e2=[sum(cis(2*(a.ψ[i]+2a.η[i])) for i in 1:a.num) for a in angles]
dp=DevicePlan(obs);grid=PixelGrid(32);metrics=Dict{String,Any}()
try
@testset "raw HWP Fourier moments and demodulation" begin
    for mode in (:constant,:cos2,:sin2,:cos4,:sin4)
        mean=scan_moments_gpu(mp,angles;method=:gemm,hwp_mode=mode,demodulate_hwp=true)
        expected=Array(mean);CUDA.unsafe_free!(mean)
        for method in (:gemm,:direct)
            state=RawMomentState(mp,geo.first_pixel:geo.first_pixel+geo.pixel_count-1;hwp_mode=mode,demodulate_hwp=true)
            try
                for range in (1:1,2:991,992:obs.n_samples)
                    chunk=geometry_chunk(dp,grid,range)
                    try
                        @test hasproperty(chunk,:eta)
                        @test maximum(abs.(Array(chunk.eta).-eta[range]))<1e-12
                        add_chunk!(state,chunk;method)
                    finally;free_chunk!(chunk);end
                end
                error=maximum(abs.(Array(state.sums)[:,:,:,:,positions]./reshape(hits,1,1,1,1,:)-expected))
                @test error<2e-12
                @test Array(state.hits)[positions]==hits
                @test maximum(abs.(Array(state.psi2)[positions]-e2)./hits)<1e-12
                metrics[string(mode,"_",method)]=error
            finally;free!(state);end
        end
    end
    state=RawMomentState(mp,geo.first_pixel:geo.first_pixel+geo.pixel_count-1;demodulate_hwp=true)
    chunk=geometry_chunk(dp,grid,1:64)
    try
        missing=(pixel=chunk.pixel,psi=chunk.psi,alpha=chunk.alpha,beta=chunk.beta,gamma=chunk.gamma)
        @test_throws ArgumentError add_chunk!(state,missing)
        fill!(chunk.eta,NaN)
        @test_throws ArgumentError add_chunk!(state,chunk)
        @test all(iszero,Array(state.hits))
    finally;free_chunk!(chunk);free!(state);end
end
finally
    close!(dp);close!(grid);CUDA.unsafe_free!(active.positions)
end
open(joinpath(output,"hwp_moments_summary.toml"),"w") do io;TOML.print(io,metrics);end
