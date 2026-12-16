using Scanvolver,HDF5,SHA,Test
include(joinpath(pkgdir(Scanvolver),"ext/gpu_pointing/checkpoint.jl"))
using .PointingCheckpoints
root=only(ARGS);ispath(root) && error("refusing existing test directory");mkpath(root)
const NP=4103;const ND=3;const NS=9
const blocks=[(;first_ring=i,last_ring=i,first_pixel=first(p),last_pixel=last(p)) for (i,p) in enumerate((1:700,701:2200,2201:NP))]
const fields=("map","hits","detector_psi2_sum","detector_psi4_sum","weighted_rhs","weight_sum","h2","h4","inverse_condition","prepass_expected_hits")
function addresses(file)
    Dict(name=>begin
        d=file[name]
        try;sort!([(UInt64(x.addr),UInt64(x.size)) for x in HDF5._get_chunk_info_all_by_iter(d)])
        finally;close(d);end
    end for name in fields)
end
function fill_block(w,i)
    p=blocks[i].first_pixel:blocks[i].last_pixel;n=length(p)
    w.ds.map[p,:,:]=fill(Float64(i),n,3,NS)
    w.ds.hits[p,:]=ones(Int64,n,ND)
    w.ds.det_psi2[p,:]=fill(ComplexF64(i,1),n,ND)
    w.ds.det_psi4[p,:]=fill(ComplexF64(i,2),n,ND)
    w.ds.rhs[p,:,:]=fill(ComplexF64(i,3),n,2,NS)
    for d in (w.ds.weight,w.ds.ic);d[p]=fill(Float64(i),n);end
    for d in (w.ds.h2,w.ds.h4);d[p]=fill(ComplexF64(i),n);end
    commit_block!(w,i,ND*n,n;hit_checked=true)
end

@testset "all checkpoint chunks exist before the first commit" begin
    path=joinpath(root,"maps.h5")
    w=open_checkpoint(path,NP,ND,NS,blocks,"allocation-test","allocation-test";verify_hits=true)
    initial=Dict();size0=0
    try
        @test read(HDF5.attributes(w.file)["checkpoint_chunk_allocation"])=="early"
        for name in fields
            d=w.file[name];p=HDF5.get_create_properties(d)
            try
                @test p.alloc_time==:early
                @test HDF5.get_num_chunks(d)==prod(cld.(size(d),p.chunk))
            finally;close(p);close(d);end
        end
        @test all(isnan,read(w.ds.map))
        @test all(iszero,read(w.ds.hits))
        @test all(iszero,read(w.expected))
        initial=addresses(w.file);size0=filesize(path)
        for d in 1:ND;store_expected_hits!(w,d,[b.last_pixel-b.first_pixel+1 for b in blocks]);end
        fill_block(w,1)
        # Garbage in an uncommitted slot must still be hidden by the reader.
        w.ds.map[701:701,:,:]=fill(17.,1,3,NS);HDF5.flush(w.file)
        partial=read_pointing_hdf5(path;require_complete=false)
        @test count(partial.committed_pixels)==700
        @test all(isnan,partial.map[.!partial.committed_pixels,:,:])
        @test addresses(w.file)==initial
        # HDF5 may trim unused metadata padding from the tail on flush.
        @test filesize(path)<=size0
        @test maximum(sum(t) for v in values(initial) for t in v)<=filesize(path)
    finally;close_checkpoint!(w);end
    w=open_checkpoint(path,NP,ND,NS,blocks,"allocation-test","allocation-test";resume=true,verify_hits=true)
    try
        @test read(w.done)==UInt8[1,0,0]
        for i in 2:3;fill_block(w,i);end
        w.state[1]=UInt8(1);HDF5.flush(w.file)
        @test addresses(w.file)==initial
        @test filesize(path)<=size0
        @test maximum(sum(t) for v in values(initial) for t in v)<=filesize(path)
    finally;close_checkpoint!(w);end
    @test all(read_pointing_hdf5(path).committed_pixels)
    # Real properties are checked: a copied metadata label is insufficient.
    for name in ("hits","prepass_expected_hits")
        target=joinpath(root,"legacy_"*name*".h5")
        cp(path,target;follow_symlinks=true)
        h5open(target,"r+") do f
            values=read(f[name]);delete_object(f,name)
            d=create_dataset(f,name,Int64,size(values);chunk=(min(size(values,1),1024),1))
            write(d,values);close(d)
        end
        before=bytes2hex(sha256(read(target)))
        @test_throws ArgumentError open_checkpoint(target,NP,ND,NS,blocks,"allocation-test","allocation-test";resume=true,verify_hits=true)
        @test bytes2hex(sha256(read(target)))==before
        @test all(read_pointing_hdf5(target).committed_pixels)
    end
end
