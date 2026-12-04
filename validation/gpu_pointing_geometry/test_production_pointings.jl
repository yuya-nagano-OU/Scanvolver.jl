using Scanvolver,Falcons,CUDA,Healpix,HDF5,TOML,Test,LinearAlgebra
ext=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
const Adapter=ext.FalconsDeviceAdapter
function landmark_kernel!(out,pixel,data,indices,resolution)
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    if i<=length(indices)
        q=Adapter.sample_quaternion(data,indices[i],1)
        theta,phi,psi=Falcons.compute_pointing_and_orientation(q)
        out[1,i]=theta;out[2,i]=phi;out[3,i]=psi
        pixel[i]=Adapter.pixel_index(resolution,theta,phi)
    end
    nothing
end
function main(ARGS)
    config,chronological,output=ARGS;mkpath(output)
    cfg=TOML.parsefile(config);obs=ext.GPUOnTheFly.observation(cfg,cfg["detector"][1])
    ranges=[1:1024,78_840_001:78_841_024,156_816_001:156_817_024]
    indices=reduce(vcat,collect.(ranges));expected=zeros(3,length(indices))
    h5open(chronological) do f
        for (j,range) in enumerate(ranges),(r,name) in enumerate(("theta","phi","psi"))
            expected[r,(j-1)*1024+1:j*1024]=f[name][range]
        end
    end
    cpu=zeros(size(expected));host,_=Falcons._plan_data(obs,Ecliptic,1)
    for (j,range) in enumerate(ranges)
        data=Falcons._anchor_block(host,first(range),last(range))
        for (i,k) in enumerate(range)
            cpu[:,(j-1)*1024+i].=Falcons.compute_pointing_and_orientation(Falcons._sample_quat(data,k,1))
        end
    end
    CUDA.device!(0);dp=Adapter.DevicePlan(obs;coordinates=Ecliptic,max_chunk_samples=4096)
    ids=CuArray(indices);out=CUDA.zeros(Float64,3,length(indices));pixel=CUDA.zeros(Int,length(indices));resolution=Resolution(512)
    actual=nothing;pixels=nothing
    try
        @test Adapter.device_analytic_interpolation(dp)
        Adapter.device_block(dp,1:1,1) do data
            @cuda threads=256 blocks=cld(length(indices),256) landmark_kernel!(out,pixel,data,ids,resolution)
        end
        actual=Array(out);pixels=Array(pixel)
    finally
        Adapter.close!(dp);foreach(CUDA.unsafe_free!,(ids,out,pixel))
    end
    wrap(x)=atan(sin(x),cos(x))
    delta=actual-expected
    psi=maximum(abs.(wrap.(delta[3,:])))
    vector(theta,phi)=[sin(theta)*cos(phi),sin(theta)*sin(phi),cos(theta)]
    angular=maximum(norm(vector(actual[1,i],actual[2,i])-vector(expected[1,i],expected[2,i])) for i in eachindex(indices))
    expected_pixels=[ang2pixRing(resolution,expected[1,i],expected[2,i]) for i in eachindex(indices)]
    mismatches=count(pixels.!=expected_pixels)
    rz(x)=[cos(x) -sin(x) 0;sin(x) cos(x) 0;0 0 1]
    ry(x)=[cos(x) 0 sin(x);0 1 0;-sin(x) 0 cos(x)]
    rotation(a)=rz(a[2])*ry(a[1])*rz(a[3])
    cpu_rotation_error=maximum(norm(rotation(actual[:,i])-rotation(cpu[:,i])) for i in eachindex(indices))
    cpu_psi_error=maximum(abs.(wrap.(actual[3,:]-cpu[3,:])))
    @testset "existing LBS year/5Hz pointing landmarks" begin
        @test length(indices)==3072
        @test mismatches==0
        @test angular<1e-8
        @test psi<1e-8
        @test cpu_rotation_error<1e-12
        @test pixels==[ang2pixRing(resolution,cpu[1,i],cpu[2,i]) for i in eachindex(indices)]
    end
    h5open(joinpath(output,"landmarks.h5"),"w") do f
        f["sample_indices"]=indices;f["gpu_pointings"]=actual;f["cached_pointings"]=expected;f["pixels"]=pixels;f["cpu_latest_pointings"]=cpu
    end
    summary=Dict("samples"=>length(indices),"pixel_mismatches"=>mismatches,"direction_vector_error"=>angular,"psi_phase_error"=>psi,
        "scan_samples"=>obs.n_samples,"cpu_latest_rotation_error"=>cpu_rotation_error,"cpu_latest_psi_phase_error"=>cpu_psi_error,"note"=>"landmarks only, not an assertion of bit-identical full legacy cache")
    open(io->TOML.print(io,summary),joinpath(output,"pointing_summary.toml"),"w")
    println(summary)
end
main(ARGS)
