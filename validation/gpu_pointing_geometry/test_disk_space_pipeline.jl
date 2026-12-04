using Scanvolver,Falcons,CUDA,HDF5,TOML,SHA,Test
config,inputs,root=ARGS;ispath(root) && error("refusing existing output");mkpath(root)
cfg=TOML.parsefile(config);cfg["harmonics"]["nside"]=8
for d in cfg["detector"];d["duration_s"]=86400.0;d["start_time_s"]=0.0;d["beam_index"]=1;end
CUDA.device!(0);CUDA.allowscalar(false)
settings=(;band_rings=4,max_pixels=73,l_tile=4,chunk_capacity=4096,coverage_block=32,workspace_limit=16<<20,
           sky_batch_size=1,reclaim_per_band=false,device_budget_bytes=2<<30)
fixed(n)=path->(;filesystem="injected",available_bytes=n)
hashfile(p)=bytes2hex(sha256(read(p)))
snapshot(folder)=Dict(relpath(joinpath(b,f),folder)=>hashfile(joinpath(b,f)) for (b,_,files) in walkdir(folder) for f in files)
aux(layout)=(1<<20)+2layout.config_bytes+256layout.nblocks
caught(f)=try;f();nothing;catch e;e;end
inputs_before=snapshot(inputs);records=Dict{String,Any}()
single=joinpath(root,"missing_parent","single")
layout=nothing

@testset "single GPU: preflight before creation, exact boundary and real allocation" begin
    dry=convolve_pointing_to_hdf5(cfg,inputs,single;settings...,disk_space_only=true)
    global layout=dry.layout
    @test !ispath(joinpath(root,"missing_parent"))
    @test layout.npix==768 && layout.ndet==2 && layout.nsamples==[86400,86400] && layout.coverage_block==32
    @test only(dry.filesystems).anchor==root
    need=dry.required_bytes
    checkpoint=pointing_checkpoint_bytes(layout.npix,layout.ndet,layout.nsky,layout.nblocks;config_bytes=layout.config_bytes)
    coverage=[Scanvolver.pointing_coverage_bytes(n,32,layout.nblocks) for n in layout.nsamples]
    @test need==checkpoint.total_bytes+sum(c.total_bytes for c in coverage)+aux(layout)
    err=caught(()->convolve_pointing_to_hdf5(cfg,inputs,single;settings...,band_limit=1,disk_space_probe=fixed(need-1)))
    @test err isa InsufficientDiskSpaceError && err.report.missing_bytes==1 && err.report.required_bytes==need
    @test !ispath(joinpath(root,"missing_parent"))
    first=convolve_pointing_to_hdf5(cfg,inputs,single;settings...,band_limit=1,disk_space_probe=fixed(need))
    @test !first["complete"] && first["completed_blocks"]==1
    @test first["disk_space"]["required_bytes"]==need && first["disk_space"]["sufficient"]
    @test only(first["disk_space"]["filesystems"])["available_bytes"]==need
    maps=joinpath(single,"maps.h5")
    @test checkpoint.data_bytes<=filesize(maps)<=checkpoint.total_bytes
    @test stat(maps).blocks*512<=checkpoint.total_bytes
    sizes=Dict{String,Any}("maps.h5"=>Dict("data"=>checkpoint.data_bytes,"estimate"=>checkpoint.total_bytes,
        "file_size"=>filesize(maps),"physical"=>stat(maps).blocks*512))
    for d in 1:2
        path=Scanvolver.pointing_coverage_path(single,d)
        @test coverage[d].data_bytes<=filesize(path)<=coverage[d].total_bytes
        @test stat(path).blocks*512<=coverage[d].total_bytes
        sizes["coverage_$d.h5"]=Dict("data"=>coverage[d].data_bytes,"estimate"=>coverage[d].total_bytes,
            "file_size"=>filesize(path),"physical"=>stat(path).blocks*512)
    end
    records["single_new"]=Dict("required_bytes"=>need,"layout"=>Dict(String(k)=>v for (k,v) in pairs(layout)),"files"=>sizes)
end

@testset "single GPU resume needs no second checkpoint and keeps bytes on shortage" begin
    before=snapshot(single)
    dry=convolve_pointing_to_hdf5(cfg,inputs,single;settings...,resume=true,disk_space_only=true)
    @test dry.required_bytes==aux(layout)
    @test all(f.exists for f in dry.files if f.role!="auxiliary")
    @test dry.required_bytes<pointing_checkpoint_bytes(layout.npix,layout.ndet,layout.nsky,layout.nblocks).total_bytes
    err=caught(()->convolve_pointing_to_hdf5(cfg,inputs,single;settings...,resume=true,disk_space_probe=fixed(aux(layout)-1)))
    @test err isa InsufficientDiskSpaceError && err.report.missing_bytes==1
    @test snapshot(single)==before
    last=convolve_pointing_to_hdf5(cfg,inputs,single;settings...,resume=true,disk_space_probe=fixed(aux(layout)))
    @test last["complete"] && last["resumed_blocks"]==1 && last["disk_space"]["required_bytes"]==aux(layout)
    @test last["counts"]["prepass_samples"]==0
    records["single_resume"]=Dict("required_bytes"=>dry.required_bytes,"before_sha256"=>before)
end

@testset "planner and fixed-plan execution share the estimate" begin
    plan=plan_pointing_convolution(cfg,inputs;device=0,device_budget_bytes=1<<30,max_pixels=73,
        max_l_tile=16,max_chunk_capacity=4096,max_band_rings=8,coverage_block=32)
    @test plan.metadata["disk_space_required_bytes"]==plan.disk_space.required_bytes
    @test sort(collect(keys(plan.disk_space.by_role)))==["auxiliary","checkpoint","coverage"]
    @test sum(values(plan.disk_space.by_role))==plan.disk_space.required_bytes
    @test all(f->!isabspath(f.path),plan.disk_space.files)
    @test !isempty(sprint(io->TOML.print(io,plan.metadata)))
    target=joinpath(root,"planned_parent","run")
    dry=convolve_pointing_to_hdf5(cfg,inputs,target;plan.options...,disk_space_only=true)
    @test dry.required_bytes==plan.disk_space.required_bytes
    @test [basename(f.path) for f in dry.files]==[basename(f.path) for f in plan.disk_space.files]
    err=caught(()->convolve_pointing_to_hdf5(cfg,inputs,target;plan.options...,disk_space_probe=fixed(dry.required_bytes-1)))
    @test err isa InsufficientDiskSpaceError
    @test !ispath(joinpath(root,"planned_parent"))
    resumed=plan_pointing_convolution(cfg,inputs;device=0,device_budget_bytes=2<<30,resume_from=single)
    @test resumed.disk_space.required_bytes==aux(layout)
    @test all(f->isabspath(f.path),resumed.disk_space.files)
    records["plan"]=Dict("new_required_bytes"=>plan.disk_space.required_bytes,"resume_required_bytes"=>resumed.disk_space.required_bytes)
end

@testset "merge: read-only shards, new destination and resume accounting" begin
    source=joinpath(single,"maps.h5");source_hash=hashfile(source)
    shards=String[];mkpath(joinpath(root,"merge_sources"))
    for rank in 0:1
        shard=joinpath(root,"merge_sources","shard_$rank.h5");cp(source,shard)
        @test !islink(shard) && stat(shard).inode!=stat(source).inode
        h5open(shard,"r+") do f
            flags=read(f["block_completed"])
            for i in eachindex(flags);flags[i]=UInt8((i-1)%2==rank);end
            f["block_completed"][:]=flags;f["run_state"][:]=UInt8[3]
        end
        push!(shards,shard)
    end
    shard_hashes=Dict(s=>hashfile(s) for s in shards)
    dest=joinpath(root,"merge_missing_parent","merged")
    dry=merge_pointing_hdf5(shards,dest;disk_space_only=true)
    m=dry.layout
    @test (m.npix,m.ndet,m.nsky,m.nblocks)==(layout.npix,layout.ndet,layout.nsky,layout.nblocks) && m.verify_hits
    checkpoint=pointing_checkpoint_bytes(m.npix,m.ndet,m.nsky,m.nblocks;config_bytes=m.config_bytes)
    @test dry.required_bytes==checkpoint.total_bytes+aux(m)
    @test !ispath(joinpath(root,"merge_missing_parent"))
    err=caught(()->merge_pointing_hdf5(shards,dest;disk_space_probe=fixed(dry.required_bytes-1)))
    @test err isa InsufficientDiskSpaceError && err.report.missing_bytes==1
    @test !ispath(joinpath(root,"merge_missing_parent"))
    @test all(hashfile(s)==h for (s,h) in shard_hashes)
    partial=merge_pointing_hdf5(shards[1:1],dest;require_complete=false,disk_space_probe=fixed(dry.required_bytes))
    @test !partial["complete"] && partial["disk_space"]["required_bytes"]==dry.required_bytes
    merged=joinpath(dest,"maps.h5")
    @test checkpoint.data_bytes<=filesize(merged)<=checkpoint.total_bytes
    before=snapshot(dest)
    again=merge_pointing_hdf5(shards,dest;resume=true,disk_space_only=true)
    @test again.required_bytes==aux(m)
    err=caught(()->merge_pointing_hdf5(shards,dest;resume=true,disk_space_probe=fixed(aux(m)-1)))
    @test err isa InsufficientDiskSpaceError
    @test snapshot(dest)==before
    done=merge_pointing_hdf5(shards,dest;resume=true,disk_space_probe=fixed(aux(m)))
    @test done["complete"] && done["disk_space"]["required_bytes"]==aux(m)
    x=read_pointing_hdf5(merged);y=read_pointing_hdf5(source)
    @test isequal(x.map,y.map) && x.hits==y.hits
    @test all(hashfile(s)==h for (s,h) in shard_hashes)
    @test hashfile(source)==source_hash
    # An explicit opt-out never observes the filesystem.
    off=merge_pointing_hdf5(shards,joinpath(root,"merge_unchecked");disk_space_check=false,
        disk_space_probe=path->error("probe must not run"))
    @test off["complete"] && off["disk_space"]["checked"]==false
    records["merge"]=Dict("new_required_bytes"=>dry.required_bytes,"resume_required_bytes"=>again.required_bytes,
        "file_size"=>filesize(merged),"data"=>checkpoint.data_bytes,"estimate"=>checkpoint.total_bytes)
end
@test snapshot(inputs)==inputs_before
open(io->TOML.print(io,records;sorted=true),joinpath(root,"disk_space_records.toml"),"w")
println("Single-GPU, planner, fixed-plan, resume and merge disk-space preflight checks passed")
