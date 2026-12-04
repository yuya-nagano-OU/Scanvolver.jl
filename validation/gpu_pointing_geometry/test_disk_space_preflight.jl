using Scanvolver,HDF5,SHA,TOML,Test
include(joinpath(pkgdir(Scanvolver),"ext/gpu_pointing/checkpoint.jl"))
using .PointingCheckpoints
root=only(ARGS);ispath(root) && error("refusing existing test directory");mkpath(root)
const SV=Scanvolver
blocks_for(np,nb)=[(;first_ring=i,last_ring=i,first_pixel=1+(i-1)*cld(np,nb),last_pixel=min(np,i*cld(np,nb))) for i in 1:nb]
fixed(n)=path->(;filesystem="fs",available_bytes=n)
hashfile(path)=bytes2hex(sha256(read(path)))

@testset "exact chunk-rounded schema bytes" begin
    # Hand-computed independently of the implementation: 4103 pixels need five
    # 1024-pixel chunks and nine skies two 8-sky chunks; edge chunks are whole.
    e=pointing_checkpoint_bytes(4103,3,9,3;config_bytes=1000)
    bytes=Dict(d.name=>d.bytes for d in e.datasets)
    @test bytes["map"]==5*2*(1024*3*8*8)
    @test bytes["hits"]==5*3*(1024*8)
    @test bytes["detector_psi2_sum"]==bytes["detector_psi4_sum"]==5*3*(1024*16)
    @test bytes["weighted_rhs"]==5*2*(1024*2*8*16)
    @test bytes["weight_sum"]==bytes["inverse_condition"]==5*1024*8
    @test bytes["h2"]==bytes["h4"]==5*1024*16
    @test bytes["prepass_expected_hits"]==3*(3*8)
    @test bytes["pixel_blocks"]==3*4*8 && bytes["run_state"]==1
    @test bytes["block_completed"]==bytes["block_hits_verified"]==3 && bytes["prepass_completed"]==3
    @test bytes["block_selected_hits"]==bytes["block_valid_pixels"]==24
    @test e.data_bytes==5447906 && e.chunks==88
    @test e.metadata_bytes==(1<<20)+128*88+256*3+192*3+2*1000
    @test e.total_bytes==e.data_bytes+e.metadata_bytes
    legacy=pointing_checkpoint_bytes(4103,3,9,3;verify_hits=false)
    @test e.data_bytes-legacy.data_bytes==72+3+3 && legacy.chunks==85
    # nside512, 1000 detectors: Int64 hits plus two ComplexF64 sums are 40 bytes
    # per pixel and detector, 125.8 GB before maps, RHS and metadata.
    big=pointing_checkpoint_bytes(12*512^2,1000,1,1536)
    det=Dict(d.name=>d.bytes for d in big.datasets)
    @test det["hits"]+det["detector_psi2_sum"]+det["detector_psi4_sum"]==40*12*512^2*1000==125_829_120_000
    @test big.total_bytes>125_829_120_000
    c=SV.pointing_coverage_bytes(1001,128,3)
    @test c.data_bytes==8*8+12*3 && c.total_bytes==c.data_bytes+(64<<10)
end

@testset "checked arithmetic and argument validation" begin
    @test_throws OverflowError pointing_checkpoint_bytes(typemax(Int)÷2,2,1,1)
    @test_throws OverflowError pointing_checkpoint_bytes(3_000_000_000,1_000_000_000,1,1)
    @test_throws OverflowError pointing_checkpoint_bytes(1024,1,1,1;config_bytes=typemax(Int)÷2+1)
    @test_throws OverflowError SV.pointing_coverage_bytes(typemax(Int),1,1)
    for bad in (0,-1,true,1.5)
        @test_throws ArgumentError pointing_checkpoint_bytes(bad,1,1,1)
        @test_throws ArgumentError pointing_checkpoint_bytes(1,1,1,bad)
    end
    @test_throws ArgumentError pointing_checkpoint_bytes(10,1,1,1;config_bytes=-1)
    @test_throws ArgumentError SV.pointing_coverage_bytes(10,0,1)
    huge=[(;path=joinpath(root,"x$i.h5"),role="checkpoint",bytes=typemax(Int)÷2+1,exists=false,required_bytes=typemax(Int)÷2+1) for i in 1:2]
    @test_throws OverflowError disk_space_report(huge;probe=fixed(typemax(Int)))
    @test_throws ArgumentError disk_space_report(huge[1:1];probe=path->(;filesystem="fs",available_bytes=-1))
    @test_throws ArgumentError pointing_disk_requirement(root;npix=8,ndet=2,nsky=1,nblocks=1,nsamples=[10])
end

@testset "real HDF5 allocation matches the shared schema" begin
    records=Dict{String,Any}()
    for (np,nd,ns,nb,verify) in ((4103,3,9,3,true),(4103,3,9,3,false),(49152,8,2,24,true),(196608,32,4,96,true))
        path=joinpath(root,"real_$(np)_$(nd)_$(ns)_$(verify).h5")
        w=open_checkpoint(path,np,nd,ns,blocks_for(np,nb),"fingerprint","provenance";verify_hits=verify)
        close_checkpoint!(w)
        e=pointing_checkpoint_bytes(np,nd,ns,nb;verify_hits=verify,config_bytes=sizeof("provenance"))
        table=Dict(d.name=>d for d in SV.pointing_checkpoint_datasets(np,nd,ns,nb;verify_hits=verify))
        expected=Dict(d.name=>d.bytes for d in e.datasets)
        h5open(path,"r") do f
            @test Set(keys(f))==Set(keys(table))
            for name in keys(f)
                d=f[name];p=HDF5.get_create_properties(d)
                try
                    @test eltype(d)==table[name].eltype
                    @test size(d)==table[name].dims
                    chunked=HDF5.API.h5p_get_layout(p)==HDF5.API.H5D_CHUNKED
                    @test chunked==(table[name].chunk!==nothing)
                    chunked && @test p.chunk==table[name].chunk
                    @test Int(HDF5.API.h5d_get_storage_size(d))==expected[name]
                finally;close(p);close(d);end
            end
        end
        physical=stat(path).blocks*512
        @test e.data_bytes<=filesize(path)<=e.total_bytes
        @test physical<=e.total_bytes
        records["$(np)_$(nd)_$(ns)_$(nb)_$(verify)"]=Dict("estimate_total"=>e.total_bytes,"data"=>e.data_bytes,
            "metadata_allowance"=>e.metadata_bytes,"file_size"=>filesize(path),"physical"=>physical,"chunks"=>e.chunks,
            "observed_overhead"=>filesize(path)-e.data_bytes)
    end
    open(io->TOML.print(io,records;sorted=true),joinpath(root,"allocation_comparison.toml"),"w")
end

@testset "requirements, boundaries and nonexistent directories" begin
    layout=(;npix=4103,ndet=3,nsky=9,nblocks=3,nsamples=[1000,2000,3000],coverage_block=128,config_bytes=500)
    target=joinpath(root,"new","deeper","run")
    files=pointing_disk_requirement(target;layout...)
    @test [f.role for f in files]==["checkpoint","coverage","coverage","coverage","auxiliary"]
    @test files[1].bytes==pointing_checkpoint_bytes(4103,3,9,3;config_bytes=500).total_bytes
    @test files[3].bytes==SV.pointing_coverage_bytes(2000,128,3).total_bytes
    @test basename(files[2].path)=="coverage_1.h5"
    @test files[end].bytes==(1<<20)+2*500+256*3
    need=sum(f.required_bytes for f in files)
    seen=String[];probe=path->(push!(seen,path);(;filesystem="fs",available_bytes=need))
    ok=disk_space_report(files;probe)
    @test ok.sufficient && ok.missing_bytes==0 && ok.required_bytes==need
    @test unique(seen)==[root] && only(ok.filesystems).anchor==root
    @test !ispath(joinpath(root,"new"))
    short=disk_space_report(files;probe=fixed(need-1))
    @test !short.sufficient && short.missing_bytes==1
    @test only(short.filesystems).required_bytes==need && only(short.filesystems).available_bytes==need-1
    err=InsufficientDiskSpaceError(short)
    text=sprint(showerror,err)
    @test occursin("needed $need bytes",text) && occursin("available $(need-1) bytes",text) && occursin("missing 1 bytes",text)
    @test occursin("not reserved",text)
    @test !ispath(joinpath(root,"new"))
    summary=SV.disk_space_summary(short)
    @test occursin("missing_bytes = 1",sprint(io->TOML.print(io,summary)))
    # The real probe uses the nearest existing ancestor as well.
    real=disk_space_report(files)
    @test only(real.filesystems).anchor==root && only(real.filesystems).available_bytes>0
    @test !ispath(joinpath(root,"new"))
end

@testset "resume counts only files that do not exist" begin
    run=joinpath(root,"resume_run");mkpath(run)
    w=open_checkpoint(joinpath(run,"maps.h5"),4103,3,9,blocks_for(4103,3),"f","p";verify_hits=true);close_checkpoint!(w)
    write(SV.pointing_coverage_path(run,1),"coverage one")
    before=Dict(name=>hashfile(joinpath(run,name)) for name in readdir(run))
    layout=(;npix=4103,ndet=3,nsky=9,nblocks=3,nsamples=[1000,2000,3000],coverage_block=128,config_bytes=500)
    files=pointing_disk_requirement(run;layout...)
    @test files[1].exists && files[1].required_bytes==0
    @test files[2].exists && files[2].required_bytes==0
    missing_coverage=sum(SV.pointing_coverage_bytes(n,128,3).total_bytes for n in (2000,3000))
    aux=(1<<20)+2*500+256*3
    need=sum(f.required_bytes for f in files)
    @test need==missing_coverage+aux
    @test need<pointing_checkpoint_bytes(4103,3,9,3).total_bytes
    @test disk_space_report(files;probe=fixed(need)).sufficient
    @test !disk_space_report(files;probe=fixed(need-1)).sufficient
    @test Dict(name=>hashfile(joinpath(run,name)) for name in readdir(run))==before
end

@testset "multi-worker aggregate and separate filesystems" begin
    layout=(;npix=4103,ndet=3,nsky=9,nblocks=3,nsamples=[1000,2000,3000],coverage_block=128,config_bytes=500)
    parent=joinpath(root,"parallel_new")
    shard_files=[pointing_disk_requirement(joinpath(parent,"gpu_$i");layout...) for i in 0:1]
    merge_files=pointing_disk_requirement(parent;layout...,coverage=false)
    shard=sum(f.required_bytes for f in shard_files[1]);merged=sum(f.required_bytes for f in merge_files)
    @test merge_files[1].role=="checkpoint" && length(merge_files)==2
    total=2shard+merged
    all_files=vcat(shard_files...,merge_files)
    # Each child alone would pass against the same free bytes; the sum does not.
    @test disk_space_report(shard_files[1];probe=fixed(total-1)).sufficient
    @test disk_space_report(merge_files;probe=fixed(total-1)).sufficient
    agg=disk_space_report(all_files;probe=fixed(total-1))
    @test !agg.sufficient && agg.required_bytes==total && agg.missing_bytes==1
    @test disk_space_report(all_files;probe=fixed(total)).sufficient
    # Partially prepared: one existing shard checkpoint is not counted again.
    mkpath(joinpath(parent,"gpu_0"))
    w=open_checkpoint(joinpath(parent,"gpu_0","maps.h5"),4103,3,9,blocks_for(4103,3),"f","p";verify_hits=true);close_checkpoint!(w)
    partial=vcat([pointing_disk_requirement(joinpath(parent,"gpu_$i");layout...) for i in 0:1]...,merge_files)
    @test sum(f.required_bytes for f in partial)==total-pointing_checkpoint_bytes(4103,3,9,3;config_bytes=500).total_bytes
    # Different mounts are compared separately and never added together.
    a=joinpath(root,"mount_a");b=joinpath(root,"mount_b");mkpath(a);mkpath(b)
    split=vcat(pointing_disk_requirement(joinpath(a,"run");layout...),pointing_disk_requirement(joinpath(b,"run");layout...))
    each=sum(f.required_bytes for f in split)÷2
    probe=path->(;filesystem=startswith(path,a) ? "A" : "B",available_bytes=startswith(path,a) ? each : each-1)
    r=disk_space_report(split;probe)
    @test length(r.filesystems)==2 && !r.sufficient && r.missing_bytes==1
    @test [g.required_bytes for g in r.filesystems]==[each,each]
    @test [g.missing_bytes for g in r.filesystems]==[0,1]
    @test disk_space_report(split;probe=path->(;filesystem=startswith(path,a) ? "A" : "B",available_bytes=each)).sufficient
end
println("Disk-space schema, allocation, boundary, overflow, resume and aggregate checks passed")
