using Scanvolver,Falcons,HDF5,Test,SHA
ext=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
# The metadata under test scales with the number of pixel blocks and the
# provenance text, not with the map size. One-pixel blocks of an nside64 grid
# give more blocks (49152) than the former nside512/73-pixel plan (~43000),
# while the early-allocated 21-sky checkpoint stays near 70 MB instead of 4.5 GB.
const NSIDE=64;const NSKY=21;const NDET=1;const NPIX=12NSIDE^2
cp0=ConvolutionParams(nside_output=NSIDE,lstart=0,lstop=2NSIDE,lmax=2NSIDE,numofsky=2,numofbeam=1,bnmax=30,κ=16)
mp=automatic_scan_plan(cp0;beta_order=16,precision=Float64)
plan=ext.GPUWorkPlanning.plan_pixel_blocks(cp0,mp;band_rings=16,max_pixels=1,budget_bytes=8<<30)
output=only(ARGS);ispath(output) && error("refusing existing test directory");mkpath(output)
nblocks=length(plan.blocks);path=joinpath(output,"maps.h5")
provenance="fixture = true\n#"*repeat("x",3<<20)
layout=permutedims(reduce(hcat,([b.first_ring,b.last_ring,b.first_pixel,b.last_pixel] for b in plan.blocks)))
@testset "large provenance and many-block metadata in an early-allocated checkpoint" begin
    @test nblocks>40000
    @test first(plan.blocks).first_pixel==1 && last(plan.blocks).last_pixel==NPIX
    fingerprint=bytes2hex(sha256(provenance))
    w=ext.PointingCheckpoints.open_checkpoint(path,NPIX,NDET,NSKY,plan.blocks,fingerprint,provenance)
    w.state[1]=UInt8(3);ext.PointingCheckpoints.close_checkpoint!(w)
    # Disk size: every chunk is allocated before the first commit (intended,
    # see docs/checkpoint_early_allocation_20261203.md at commit 814c3a9), so the file follows
    # the shared schema estimate rather than staying sparse.
    estimate=pointing_checkpoint_bytes(NPIX,NDET,NSKY,nblocks;verify_hits=false,config_bytes=sizeof(provenance))
    @test estimate.data_bytes<=filesize(path)<=estimate.total_bytes
    h5open(path) do f
        @test read(HDF5.attributes(f)["checkpoint_chunk_allocation"])=="early"
        for d in estimate.datasets
            d.chunks>0 || continue
            dataset=f[d.name]
            try
                @test HDF5.API.h5d_get_storage_size(dataset)==d.bytes
            finally
                close(dataset)
            end
        end
        @test read(HDF5.attributes(f)["provenance_toml"])==provenance
        @test length(f["block_completed"])==nblocks
        @test read(f["pixel_blocks"])==layout
    end
    x=read_pointing_hdf5(path;pixels=1:73,skies=1:2,require_complete=false)
    @test size(x.map)==(73,3,2)
    @test all(isnan,x.map)
    @test !any(x.committed_pixels)
    @test x.run_state==3 && length(x.block_completed)==nblocks && x.provenance==provenance
    @test_throws ArgumentError read_pointing_hdf5(path;pixels=1:73,skies=1:2)
end
@testset "bounded read stays below one full map in Julia heap allocation" begin
    # CPU memory, separate from the disk size above: a 73-pixel/2-sky read
    # allocates its hyperslabs plus the per-block tables and provenance, never
    # the full (pixel,stokes,sky) map. This counts Julia GC allocations only;
    # HDF5 library buffers and process RSS are not measured here.
    read_pointing_hdf5(path;pixels=1:73,skies=1:2,require_complete=false)
    allocated=@allocated read_pointing_hdf5(path;pixels=1:73,skies=1:2,require_complete=false)
    full_map=NPIX*3*NSKY*sizeof(Float64)
    println("bounded read allocated $allocated bytes; one full map is $full_map bytes")
    @test allocated<full_map
end
