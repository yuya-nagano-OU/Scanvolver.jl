using Scanvolver,Falcons,CUDA,HDF5,TOML,Test,Statistics
include("reference_buffer.jl")
include("falcons_adapter.jl");include("gpu_geometry.jl");include("gpu_moments.jl")
using .BufferReference,.FalconsDeviceAdapter,.GPUPointingGeometry,.GPURawMoments
config,inputs,output=ARGS;mkpath(output)
cfg=TOML.parsefile(config);cfg["convolution"]["kappa"]=16;cfg["convolution"]["beta_order"]=16
metrics=Dict{String,Any}()
function map_errors(a,b)
    vals=Float64[]
    for q in 1:3,s in axes(b,3)
        v=isfinite.(b[:,q,s]);push!(vals,maximum(abs.(a[v,q,s]-b[v,q,s]))/maximum(abs.(b[v,q,s])))
    end
    vals
end
@testset "Float32 compute with Float64 statistics and precision report" begin
    reference64=buffer_reference(cfg,inputs,joinpath(output,"reference64.h5");precision=Float64)
    reference32=buffer_reference(cfg,inputs,joinpath(output,"reference32.h5");precision=Float32)
    truth=h5read(reference64,"map");old=h5read(reference32,"map")
    old_error=map_errors(old,truth)
    for (label,T) in (("Float64",Float64),("Float32",Float32))
        case=deepcopy(cfg);case["convolution"]["precision"]=label
        dir=joinpath(output,label)
        summary=convolve_pointing_to_hdf5(case,inputs,dir;band_rings=16,coverage_block=32,sky_batch_size=1,reclaim_per_band=false)
        actual=read_pointing_hdf5(joinpath(dir,"maps.h5"));err=map_errors(actual.map,truth)
        @test isfinite.(actual.map)==isfinite.(truth)
        @test actual.hits==h5read(reference64,"hits")
        @test maximum(abs.(actual.h2-h5read(reference64,"h2")))<1e-12
        @test maximum(abs.(actual.h4-h5read(reference64,"h4")))<1e-12
        @test all(err .<= (T===Float64 ? fill(1e-10,6) : 2old_error.+1e-5))
        rms_records=Any[]
        for q in 1:3,s in axes(truth,3)
            v=isfinite.(truth[:,q,s]);rms=sqrt(mean(abs2,truth[v,q,s]))
            relative=abs.(actual.map[v,q,s]-truth[v,q,s])./rms
            push!(rms_records,Dict("sky"=>s,"stokes"=>q,"median"=>median(relative),"p99"=>quantile(relative,.99),"max"=>maximum(relative)))
        end
        metrics[label]=Dict("errors"=>err,"old_float32_errors"=>old_error,"wall_seconds"=>summary["wall_seconds"],
            "footprint_payload_bytes"=>summary["footprint_payload_bytes"],"rms_records"=>rms_records,"scientific_acceptance_decided"=>false)
    end
    # Compare raw moments using exactly the Float32 Chebyshev interval.
    cp0=ConvolutionParams(nside_output=32,lstart=0,lstop=64,lmax=64,numofsky=1,numofbeam=1,bnmax=4,κ=8)
    p32=automatic_scan_plan(cp0;beta_order=8,precision=Float32)
    p64=ScanMomentPlan(kappa=p32.kappa,nmax=p32.nmax,beta_order=p32.beta_order,beta_max=Float64(p32.beta_max),precision=Float64)
    scan,inst=satellite_preset(:LiteBIRD)
    det=DetectorInfo(name="raw",sampling_rate_hz=1.0,quat=detector_quat(deg2rad(4.0),0.0))
    obs=Observation(scan,inst,det;start_time_s=0.0,duration_s=86400.0)
    pt,_=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
    buffer=build_ring_scan_buffer(cp0,pt[2,:],pt[1,:],pt[3,:]);geo=ring_geometry(cp0,64)
    active,angles=make_ring_angles(cp0,geo,buffer)
    positions=Int.(Array(active.positions));hits=[a.num for a in angles]
    baseline=scan_moments_gpu(p64,angles;method=:gemm);old32=scan_moments_gpu(p32,angles;method=:gemm)
    truth=Array(baseline);prior=maximum(abs.(Array(old32)-truth))
    dp=DevicePlan(obs);grid=PixelGrid(32);moment_records=Dict{String,Any}()
    try
        for count in (1,6)
            state=RawMomentState(p32,geo.first_pixel:geo.first_pixel+geo.pixel_count-1)
            try
                for i in 1:count
                    samples=((i-1)*obs.n_samples÷count+1):(i*obs.n_samples÷count)
                    chunk=geometry_chunk(dp,grid,samples)
                    try;add_chunk!(state,chunk)
                    finally;free_chunk!(chunk);end
                end
                raw=Array(state.sums)[:,:,:,:,positions]./reshape(hits,1,1,1,1,:)
                error=maximum(abs.(raw-truth))
                @test error<=2prior+5e-7
                @test Array(state.hits)[positions]==hits
                expected=[sum(cis(2x) for x in a.ψ) for a in angles]
                @test maximum(abs.(Array(state.psi2)[positions].-expected)./hits)<1e-12
                moment_records["chunks_$count"]=Dict("max_error"=>error,"existing_float32_error"=>prior)
            finally;free!(state);end
        end
    finally
        close!(dp);close!(grid);CUDA.unsafe_free!(active.positions)
        CUDA.unsafe_free!(baseline);CUDA.unsafe_free!(old32)
    end
    metrics["same_basis_moments"]=moment_records
end
open(joinpath(output,"precision_summary.toml"),"w") do io;TOML.print(io,metrics);end
