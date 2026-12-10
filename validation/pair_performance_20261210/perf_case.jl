# R2 practical-size timing for matched pairs (one process per case).
# nside512/lmax1024, one year at 5 Hz, 21 skies, ideal 46 rpm HWP, one base
# trajectory, five complete rings [1,256,1024,1792,2047] (both poles, equator).
# Fixed control plan identical to the 2026-12-05/06 representative-ring runs so
# that pair mode is the only change; the automatic plan is also recorded and run once.
using Scanvolver,Falcons,CUDA,HDF5,TOML,SHA,LinearAlgebra
const ROOT="/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/remaining_work_20261210/r2_perf"
const MODE,PRECISION=ARGS[1],ARGS[2]
const REPEATS=parse(Int,ARGS[3])
const OUT=joinpath(ROOT,"runs",length(ARGS)>=4 ? "$(MODE)_$(PRECISION)_$(ARGS[4])" : "$(MODE)_$(PRECISION)")
const INPUTS=joinpath(ROOT,"inputs")
const RINGS=[1,256,1024,1792,2047]
hashfile(path)=bytes2hex(sha256(read(path)))
source_snapshot()=Dict(relpath(joinpath(b,f),pkgdir(Scanvolver))=>hashfile(joinpath(b,f))
    for folder in ("src","ext") for (b,_,files) in walkdir(joinpath(pkgdir(Scanvolver),folder)) for f in files)
plain(x)=x isa Symbol ? String(x) : x
function base_cfg()
    cfg=TOML.parsefile(joinpath(INPUTS,"baseline_config.toml"))
    cfg["case_id"]="r2_perf_$(MODE)_$(PRECISION)"
    cfg["convolution"]["precision"]=PRECISION
    cfg["convolution"]["detector_pair"]=MODE
    cfg["scan"]["hwp"]="ideal"
    cfg["hwp"]=Dict("angular_speed_radpsec"=>4.817108735504349,"start_angle_rad"=>0.0)
    cfg
end
function verify(dir)
    h5open(joinpath(dir,"maps.h5")) do f
        @assert findall(==(1),read(f["block_completed"]))==RINGS
        @assert sum(read(f["prepass_expected_hits"]))==157680000
        @assert sum(read(f["block_selected_hits"]))==195084
        @assert all(==(1),read(f["block_hits_verified"])[RINGS])
        # v2: single-detector output keeps the old schema without a detector_pair attribute.
        a=HDF5.attributes(f)
        @assert haskey(a,"detector_pair") ? read(a["detector_pair"])==MODE : MODE=="none"
    end
end
function main()
    ispath(OUT) && error("refusing existing result");mkpath(OUT)
    CUDA.device!(0);CUDA.allowscalar(false);BLAS.set_num_threads(1)
    before=source_snapshot()
    cfg=base_cfg()
    control=(;device=0,band_rings=1,l_tile=4,sky_batch_size=2,chunk_capacity=1<<18,
        coverage_block=128,workspace_limit=128<<20,device_budget_bytes=32<<30)
    fixed=plan_pointing_convolution(cfg,INPUTS;control...)
    length(fixed.blocks)==2047 && all(b.first_ring==b.last_ring==i for (i,b) in enumerate(fixed.blocks)) || error("expected whole rings")
    # Automatic choice of l_tile, sky batch, chunk and workspace; whole rings kept for comparability.
    auto=plan_pointing_convolution(cfg,INPUTS;device=0,band_rings=1,device_budget_bytes=32<<30)
    open(io->TOML.print(io,Dict("fixed"=>Dict("metadata"=>fixed.metadata,"options"=>Dict(String(k)=>plain(v) for (k,v) in pairs(fixed.options))),
        "auto"=>Dict("metadata"=>auto.metadata,"options"=>Dict(String(k)=>plain(v) for (k,v) in pairs(auto.options))));sorted=true),
        joinpath(OUT,"plans.toml"),"w")
    warm_inputs=joinpath(OUT,"warm_inputs");mkpath(warm_inputs)
    for name in ("sky_alm.h5","beam_alm.h5")
        cp(joinpath(ROOT,"warm_inputs",name),joinpath(warm_inputs,name))
    end
    warm=TOML.parsefile(joinpath(pkgdir(Scanvolver),"validation/multidetector_small_case/config.toml"))
    warm["detector"]=warm["detector"][1:1];warm["convolution"]["precision"]=PRECISION
    warm["convolution"]["detector_pair"]=MODE
    warm["scan"]["mode"]="interpolated";warm["scan"]["delta_time_s"]=1.0
    warm["scan"]["start_time_simulation_s"]=0.0;warm["scan"]["hwp"]="ideal";warm["hwp"]=cfg["hwp"]
    warm_seconds=@elapsed convolve_pointing_to_hdf5(warm,warm_inputs,joinpath(OUT,"warmup");device=0,
        band_rings=1,l_tile=4,coverage_block=32,sky_batch_size=2,band_limit=1,reclaim_per_band=false)
    GC.gc(true);CUDA.reclaim()
    println("WARMED ",MODE," ",PRECISION," seconds=",warm_seconds);flush(stdout)
    runs=Dict{String,Any}[]
    for (label,plan,n) in (("fixed",fixed,REPEATS),("auto",auto,1))
        for k in 1:n
            dir=joinpath(OUT,"$(label)_$(k)")
            GC.gc(true);CUDA.reclaim()
            println("START ",label," ",k," ",time());flush(stdout)
            t0=time()
            s=convolve_pointing_to_hdf5(cfg,INPUTS,dir;plan.options...,block_indices=RINGS,reclaim_per_band=false)
            wall=time()-t0
            println("END ",label," ",k," ",time()," wall=",wall);flush(stdout)
            @assert !s["complete"] && s["completed_blocks"]==5
            verify(dir)
            push!(runs,Dict("label"=>label,"repeat"=>k,"wall_seconds"=>wall,"counts"=>s["counts"],
                "estimated_peak_bytes"=>plan.metadata["estimated_peak_bytes"],
                "l_tile"=>plan.options.l_tile,"sky_batch_size"=>plan.options.sky_batch_size,
                "chunk_capacity"=>plan.options.chunk_capacity,"workspace_limit"=>plan.options.workspace_limit))
        end
    end
    source_snapshot()==before || error("numerical source changed during measurement")
    result=Dict("status"=>"passed","mode"=>MODE,"precision"=>PRECISION,"warmup_seconds"=>warm_seconds,
        "runs"=>runs,"rings"=>RINGS,"source_commit"=>readchomp(`git -C $(pkgdir(Scanvolver)) rev-parse HEAD`),
        "script_sha256"=>hashfile(@__FILE__),"cuda"=>string(pkgversion(CUDA)),"gpu"=>CUDA.name(CUDA.device()),
        "scope"=>"5 complete rings of a full 1-year 5Hz timeline, 21 skies, 1 base trajectory, ideal 46 rpm HWP; synthetic m<=30 beam")
    open(io->TOML.print(io,result;sorted=true),joinpath(OUT,"report.toml"),"w")
    println("PASSED ",MODE," ",PRECISION)
end
main()
