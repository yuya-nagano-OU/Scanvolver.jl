# Nominal h-map generation and actual Scanvolver jitter conversions.
using Scanvolver, Falcons, CUDA, HDF5, TOML
const SV=Scanvolver
const EXT=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
const OTF=EXT.GPUOnTheFly
const Adapter=EXT.FalconsDeviceAdapter
const Geometry=EXT.GPUPointingGeometry
const CHUNK=1<<19
root=abspath(ARGS[1]);job=ARGS[2];device=parse(Int,ARGS[3])
CUDA.device!(device);CUDA.allowscalar(false)
cfg=TOML.parsefile(joinpath(root,"gaussian_scan_config.toml"))

function link_kernel!(hits,x,y,pixels,psi,eta,modes,npix)
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    stride=gridDim().x*blockDim().x
    while i<=length(pixels)
        p=pixels[i]
        CUDA.atomic_add!(pointer(hits,p),Int32(1))
        # SBM v0.5 convention: exp(+i(n psi + m HWP angle)).
        for j in eachindex(modes)
            n,m=modes[j]
            si,co=sincos(n*psi[i]+m*eta[i])
            k=p+(j-1)*npix
            CUDA.atomic_add!(pointer(x,k),co)
            CUDA.atomic_add!(pointer(y,k),si)
        end
        i+=stride
    end
    return nothing
end

function hmaps(root,cfg)
    modes=[Tuple(parse.(Int,split(line))) for line in eachline(joinpath(root,"couples.txt"))]
    ns=cfg["harmonics"]["nside"];npix=12ns^2
    obs=OTF.observation(cfg,only(cfg["detector"]))
    grid=Geometry.PixelGrid(ns);plan=Adapter.DevicePlan(obs;max_chunk_samples=CHUNK)
    hits=CUDA.zeros(Int32,npix);x=CUDA.zeros(Float64,npix,length(modes));y=similar(x);fill!(y,0)
    try
        for first_sample in 1:CHUNK:plan.nsamples
            range=first_sample:min(first_sample+CHUNK-1,plan.nsamples)
            chunk=Geometry.geometry_chunk(plan,grid,range)
            try
                @cuda threads=256 blocks=min(cld(length(range),256),65535) link_kernel!(hits,x,y,
                    chunk.pixel,chunk.psi,chunk.eta,Tuple(modes),npix)
                CUDA.synchronize()
            finally
                Geometry.free_chunk!(chunk)
            end
            if (first_sample-1)%(32CHUNK)==0 || last(range)==plan.nsamples
                println("hmaps ",last(range),"/",plan.nsamples);flush(stdout)
            end
        end
        @assert sum(Int64,Array(hits))==plan.nsamples
        h5open(joinpath(root,"hmaps.h5"),"w") do f
            f["hits"]=Array(hits);f["pairs"]=reduce(hcat,collect.(modes))
            f["real"]=Array(x);f["imag"]=Array(y)
        end
    finally
        Adapter.close!(plan);Geometry.close!(grid)
        foreach(CUDA.unsafe_free!,(hits,x,y));CUDA.reclaim()
    end
end

function run_map(root,cfg,lmax,job,device;pair=false)
    cfg["harmonics"]["lmax"]=lmax
    pair && (cfg["convolution"]["detector_pair"]="qpair")
    cfg["systematics"]=Dict{String,Any}()
    if job=="jitter"
        sigma=deg2rad(10/3600)
        cfg["systematics"]["pointing_error"]=Dict("sigma_x_rad"=>sigma,"sigma_y_rad"=>sigma,"seed"=>42)
    end
    fixture=joinpath(root,"lmax$lmax")
    out=joinpath(fixture,(pair ? "gpu_pair_" : "gpu_")*job)
    if lmax<=40
        # Auto orders cover the nominal and perturbed angular intervals.
        options=(;device,band_rings=48,max_pixels=65536,coverage_block=64,
            chunk_capacity=CHUNK,l_tile=8,sky_batch_size=1,workspace_limit=2<<30,
            device_budget_bytes=36<<30,reclaim_per_band=false)
    else
        plan=plan_pointing_convolution(cfg,joinpath(fixture,"inputs");device,
            band_rings=1,max_pixels=2048,coverage_block=32,chunk_capacity=1<<18,l_tile=16,
            sky_batch_size=1,workspace_limit=2<<30,device_budget_bytes=36<<30)
        index=findfirst(b->b.first_ring==1024==b.last_ring,plan.blocks)
        @assert index!==nothing
        options=merge(plan.options,(;block_indices=[index],reclaim_per_band=false))
    end
    summary=convolve_pointing_to_hdf5(cfg,joinpath(fixture,"inputs"),out;options...)
    @assert summary["complete"]==(lmax<=40)
    println(summary["completed_blocks"],"/",summary["planned_blocks"]," blocks; wall ",summary["wall_seconds"])
end

if job=="hmaps"
    hmaps(root,cfg)
else
    @assert job in ("jitter","nominal")
    run_map(root,cfg,parse(Int,ARGS[4]),job,device;pair=length(ARGS)>4 && ARGS[5]=="pair")
end
