using Scanvolver,Falcons,CUDA,HDF5,TOML,SHA,Test
config,inputs,root=ARGS;ispath(root) && error("refusing existing output");mkpath(root)
cfg=TOML.parsefile(config);cfg["harmonics"]["nside"]=8
for d in cfg["detector"];d["duration_s"]=86400.0;d["start_time_s"]=0.0;d["beam_index"]=1;end
CUDA.allowscalar(false)
settings=(;band_rings=4,max_pixels=73,l_tile=4,chunk_capacity=4096,coverage_block=32,workspace_limit=16<<20,
           sky_batch_size=1,reclaim_per_band=false,device_budget_bytes=2<<30)
fixed(n)=path->(;filesystem="injected",available_bytes=n)
hashfile(p)=bytes2hex(sha256(read(p)))
snapshot(folder)=Dict(relpath(joinpath(b,f),folder)=>hashfile(joinpath(b,f)) for (b,_,files) in walkdir(folder) for f in files)
aux(layout)=(1<<20)+2layout.config_bytes+256layout.nblocks
units(layout,files)=sum(f.required_bytes for f in files)
caught(f)=try;f();nothing;catch e;e;end
inputs_before=snapshot(inputs);records=Dict{String,Any}()

@testset "two GPUs: aggregate before launch, worker rechecks, resume and partial runs" begin
    parent=joinpath(root,"missing_parent");run=joinpath(parent,"parallel")
    dry=convolve_pointing_to_hdf5(cfg,inputs,run;devices=[0,1],settings...,disk_space_only=true)
    @test !ispath(parent)
    L=dry.layout
    shard=units(L,pointing_disk_requirement(joinpath(run,"gpu_0");L...,coverage=true))
    merged=units(L,pointing_disk_requirement(run;L...,coverage=false))
    @test dry.required_bytes==2shard+merged
    @test count(f->f.role=="checkpoint",dry.files)==3 && count(f->f.role=="coverage",dry.files)==2L.ndet
    @test only(dry.filesystems).anchor==root
    # Every child alone (or the merge) would pass against the same free bytes.
    @test shard<=dry.required_bytes-1 && merged<=dry.required_bytes-1
    err=caught(()->convolve_pointing_to_hdf5(cfg,inputs,run;devices=[0,1],settings...,band_limit=2,
                                               disk_space_probe=fixed(dry.required_bytes-1)))
    @test err isa InsufficientDiskSpaceError && err.report.missing_bytes==1
    @test !ispath(parent)
    first=convolve_pointing_to_hdf5(cfg,inputs,run;devices=[0,1],settings...,band_limit=2,
                                    disk_space_probe=fixed(dry.required_bytes))
    @test !first["complete"] && first["completed_blocks"]==2
    @test first["disk_space"]["required_bytes"]==dry.required_bytes
    @test first["merge_disk_space"]["checked"] && first["merge_disk_space"]["required_bytes"]==merged
    sizes=Dict{String,Any}()
    checkpoint=pointing_checkpoint_bytes(L.npix,L.ndet,L.nsky,L.nblocks;config_bytes=L.config_bytes)
    for name in ("gpu_0/maps.h5","gpu_1/maps.h5","maps.h5")
        path=joinpath(run,name)
        @test checkpoint.data_bytes<=filesize(path)<=checkpoint.total_bytes
        sizes[name]=Dict("file_size"=>filesize(path),"physical"=>stat(path).blocks*512,"estimate"=>checkpoint.total_bytes)
    end
    for id in 0:1
        worker=TOML.parsefile(joinpath(run,"gpu_$id","summary.toml"))
        # Workers checked their own shard on the real filesystem after the aggregate.
        @test worker["disk_space"]["checked"] && worker["disk_space"]["required_bytes"]==shard
        @test TOML.parsefile(joinpath(run,"gpu_$(id)_options.toml"))["disk_space_check"]==true
    end
    before=snapshot(run)
    again=convolve_pointing_to_hdf5(cfg,inputs,run;devices=[0,1],settings...,resume=true,disk_space_only=true)
    @test again.required_bytes==3aux(L)
    @test all(f.exists for f in again.files if f.role!="auxiliary")
    err=caught(()->convolve_pointing_to_hdf5(cfg,inputs,run;devices=[0,1],settings...,resume=true,
                                               disk_space_probe=fixed(3aux(L)-1)))
    @test err isa InsufficientDiskSpaceError
    @test snapshot(run)==before
    last=convolve_pointing_to_hdf5(cfg,inputs,run;devices=[0,1],settings...,resume=true,disk_space_probe=fixed(3aux(L)))
    @test last["complete"] && last["resumed_blocks"]==2 && last["disk_space"]["required_bytes"]==3aux(L)
    # A partially prepared run: only the first shard exists (independent copies).
    part=joinpath(root,"partially_prepared");mkpath(joinpath(part,"gpu_0"))
    for name in readdir(joinpath(run,"gpu_0"))
        cp(joinpath(run,"gpu_0",name),joinpath(part,"gpu_0",name))
        @test !islink(joinpath(part,"gpu_0",name))
    end
    cp(joinpath(run,"config.toml"),joinpath(part,"config.toml"))
    part_before=snapshot(part)
    p=convolve_pointing_to_hdf5(cfg,inputs,part;devices=[0,1],settings...,resume=true,disk_space_only=true)
    @test p.required_bytes==aux(L)+shard+merged
    @test snapshot(part)==part_before && !ispath(joinpath(part,"gpu_1"))
    records["parallel"]=Dict("new_required_bytes"=>dry.required_bytes,"shard_bytes"=>shard,"merge_bytes"=>merged,
        "resume_required_bytes"=>again.required_bytes,"partial_required_bytes"=>p.required_bytes,"files"=>sizes)
end
@test snapshot(inputs)==inputs_before
open(io->TOML.print(io,records;sorted=true),joinpath(root,"disk_space_parallel_records.toml"),"w")
println("Two-GPU aggregate, worker, resume and partially prepared disk-space checks passed")
