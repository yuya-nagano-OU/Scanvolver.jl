# Full-sky nside=512 comparison using production on-the-fly convolution.
using Scanvolver, Falcons, CUDA, HDF5, LinearAlgebra, TOML
const SV=Scanvolver
const EXT=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
const OTF=EXT.GPUOnTheFly
const Adapter=EXT.FalconsDeviceAdapter
const Geometry=EXT.GPUPointingGeometry
const NSIDE=512
const CHUNK=1<<19

function config(root)
    lmax=h5open(f->Int(read(HDF5.attributes(f)["lmax"])),joinpath(root,"fixture.h5"),"r")
    Dict{String,Any}(
        "scan"=>Dict{String,Any}("mode"=>"exact","preset"=>"LiteBIRD","hwp"=>"ideal",
            "start_time_simulation_s"=>0.,"output_coordinates"=>"Ecliptic","sampling_rate_hz"=>5.),
        "harmonics"=>Dict{String,Any}("nside"=>NSIDE,"lmax"=>lmax,"bnmax"=>2,"coordinates"=>"Ecliptic"),
        "convolution"=>Dict{String,Any}("precision"=>"Float64","kappa"=>(lmax>40 ? "auto" : 6),
            "beta_order"=>(lmax>40 ? "auto" : 8),"pointing_wigner_atol"=>1e-10,"rcond"=>.001),
        "detector"=>[Dict{String,Any}("name"=>"compare","focal_theta_deg"=>1.,"focal_phi_deg"=>7.,
            "orientation_deg"=>13.,"pol_angle_rad"=>0.,"weight"=>1.,"start_time_s"=>0.,
            "duration_s"=>365.25*86400,"beam_index"=>1)],
        "hwp"=>Dict{String,Any}("angular_speed_radpsec"=>.47,"start_angle_rad"=>.19,"lowell_hwp"=>"full_sum"))
end

function required_modes()
    fields=((0,0),(1,0),(-1,0),(2,-4),(-2,4),(3,-4),(-3,4),(1,-4),(-1,4))
    output=((0,0),(2,-4),(-2,4))
    canonical(n,m)=n<0 || (n==0 && m<0) ? (-n,-m) : (n,m)
    pairs=Set(canonical(a-c,b-d) for (a,b) in output for (c,d) in fields)
    union!(pairs,[(2,0),(4,0)])
    delete!(pairs,(0,0))
    return sort!(collect(pairs))
end

function link_kernel!(hits,x,y,pixels,psi,eta,modes,npix)
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    stride=gridDim().x*blockDim().x
    while i<=length(pixels)
        p=pixels[i]
        CUDA.atomic_add!(pointer(hits,p),Int32(1))
        # exp[-i(n psi_SBM + m eta)], psi_SBM=-psi_Scanvolver.
        for j in 1:length(modes)
            n,m=modes[j]
            si,co=sincos(n*psi[i]-m*eta[i])
            index=p+(j-1)*npix
            CUDA.atomic_add!(pointer(x,index),co)
            CUDA.atomic_add!(pointer(y,index),si)
        end
        i+=stride
    end
    return nothing
end

function crosslinks(root,cfg)
    obs=OTF.observation(cfg,only(cfg["detector"]))
    pairs=required_modes();npix=12NSIDE^2
    println("SBM modes: ",pairs,"; samples: ",obs.n_samples);flush(stdout)
    grid=Geometry.PixelGrid(NSIDE)
    plan=Adapter.DevicePlan(obs;max_chunk_samples=CHUNK)
    hits=CUDA.zeros(Int32,npix)
    x=CUDA.zeros(Float64,npix,length(pairs));y=CUDA.zeros(Float64,npix,length(pairs))
    start=time()
    try
        for first in 1:CHUNK:plan.nsamples
            range=first:min(first+CHUNK-1,plan.nsamples)
            chunk=Geometry.geometry_chunk(plan,grid,range)
            try
                @cuda threads=256 blocks=min(cld(length(range),256),65535) link_kernel!(hits,x,y,
                    chunk.pixel,chunk.psi,chunk.eta,Tuple(pairs),npix)
                CUDA.synchronize()
            finally
                Geometry.free_chunk!(chunk)
            end
            if (first-1)%(32CHUNK)==0 || last(range)==plan.nsamples
                println("Crosslinks ",last(range),"/",plan.nsamples," time=",round(time()-start;digits=1));flush(stdout)
            end
        end
        @assert sum(Int64,Array(hits))==plan.nsamples
        h5open(joinpath(root,"crosslinks.h5"),"w") do f
            f["hits"]=Array(hits);f["pairs"]=reduce(hcat,collect.(pairs))
            f["real"]=Array(x);f["imag"]=Array(y)
        end
    finally
        Adapter.close!(plan);Geometry.close!(grid)
        foreach(CUDA.unsafe_free!,(hits,x,y));CUDA.reclaim()
    end
    println("Crosslinks finished in ",time()-start," s");flush(stdout)
end

function highl_plan(root,cfg,device)
    plan_pointing_convolution(cfg,joinpath(root,"inputs");device,
        band_rings=16,max_pixels=8192,coverage_block=32,chunk_capacity=1<<18,l_tile=16,
        sky_batch_size=1,workspace_limit=2<<30,device_budget_bytes=36<<30)
end

function run_case(root,cfg,tag,device;pilot=false)
    out=joinpath(root,tag)
    if cfg["harmonics"]["lmax"]>40
        if isfile(joinpath(out,"maps.h5"))
            plan=plan_pointing_convolution(cfg,joinpath(root,"inputs");device,
                resume_from=out,device_budget_bytes=36<<30)
        else
            plan=highl_plan(root,cfg,device)
        end
        controls=merge(plan.options,(;reclaim_per_band=false))
        println("PLAN ",tag," blocks=",length(plan.blocks)," metadata=",plan.metadata);flush(stdout)
        if pilot
            block=cld(length(plan.blocks),2)
            controls=merge(controls,(;block_indices=[block]))
            println("PILOT block=",block," of ",length(plan.blocks)," pixels=",plan.blocks[block]);flush(stdout)
        end
    else
        controls=(;band_rings=48,max_pixels=65536,coverage_block=64,chunk_capacity=CHUNK,l_tile=8,
            sky_batch_size=1,workspace_limit=2<<30,device_budget_bytes=36<<30,reclaim_per_band=false,device)
    end
    println("START ",tag);flush(stdout)
    elapsed=@elapsed summary=convolve_pointing_to_hdf5(cfg,joinpath(root,"inputs"),out;controls...)
    if pilot
        @assert !summary["complete"]
        println("PILOT COMPLETE ",tag," elapsed ",elapsed," seconds; timing ",summary["timing_seconds"]);flush(stdout)
    else
        @assert summary["complete"]
        println("COMPLETE ",tag," elapsed ",elapsed," seconds");flush(stdout)
    end
end

root=abspath(ARGS[1]);job=ARGS[2]
device=occursin("gain",job) ? 1 : 0
CUDA.device!(device);CUDA.allowscalar(false);BLAS.set_num_threads(1)
cfg=config(root)
if job=="crosslinks"
    crosslinks(root,cfg)
elseif job=="pilot_pointing"
    cfg["systematics"]=Dict("pointing_error"=>Dict("dx_rad"=>deg2rad(1/60)*cos(.73),"dy_rad"=>deg2rad(1/60)*sin(.73)))
    run_case(root,cfg,"actual_pointing",device;pilot=true)
elseif job=="pilot_gain"
    cfg["scan"]["hwp"]="none";cfg["convolution"]["detector_pair"]="qpair"
    cfg["systematics"]=Dict("gain_error"=>Dict("plus"=>Dict("offset"=>.001),"minus"=>Dict("offset"=>-.001)))
    run_case(root,cfg,"gain_differential",device;pilot=true)
elseif job=="pointing"
    cases=(("actual_nominal",Dict{String,Any}()),
        ("actual_pointing",Dict("pointing_error"=>Dict("dx_rad"=>deg2rad(1/60)*cos(.73),"dy_rad"=>deg2rad(1/60)*sin(.73)))))
    isfile(joinpath(root,"actual_pointing","maps.h5")) && (cases=reverse(cases))
    for (tag,settings) in cases
        case=deepcopy(cfg);case["systematics"]=settings
        run_case(root,case,tag,device)
    end
elseif job=="gain"
    cfg["scan"]["hwp"]="none";cfg["convolution"]["detector_pair"]="qpair"
    cases=(("gain_nominal",Dict{String,Any}()),
        ("gain_differential",Dict("gain_error"=>Dict("plus"=>Dict("offset"=>.001),"minus"=>Dict("offset"=>-.001)))))
    isfile(joinpath(root,"gain_differential","maps.h5")) && (cases=reverse(cases))
    for (tag,settings) in cases
        case=deepcopy(cfg);case["systematics"]=settings
        run_case(root,case,tag,device)
    end
else
    error("unknown job: "*job)
end
