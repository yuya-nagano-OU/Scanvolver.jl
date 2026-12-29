using Scanvolver,Falcons,HDF5,TOML,SHA,Test
const Ext=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
using .Ext.GPUWorkPlanning
using .Ext.PointingCheckpoints: read_checkpoint_plan
root=only(ARGS);ispath(root) && error("refusing existing output");mkpath(root)

@testset "saved partitions survive budget changes and reject unsafe layouts" begin
    cp=ConvolutionParams(nside_output=8,lstart=0,lstop=64,lmax=64,numofsky=1,numofbeam=1,bnmax=4,κ=8)
    for T in (Float64,Float32),hwp in (false,true)
        mp=automatic_scan_plan(cp;beta_order=8,precision=T)
        options=(;chunk_capacity=4096,workspace_limit=16<<20,precision=T,hwp,
                   moment_buffers=hwp ? 6 : 2,group_moment_buffers=hwp ? 3 : 1,verify_hits=true)
        saved=plan_pixel_blocks(cp,mp;band_rings=8,max_pixels=73,l_tile=4,budget_bytes=2<<30,options...)
        smaller=restore_pixel_blocks(cp,mp,saved.blocks,saved.l_tile;budget_bytes=1<<30,options...)
        larger=restore_pixel_blocks(cp,mp,saved.blocks,saved.l_tile;budget_bytes=4<<30,options...)
        replanned=plan_pixel_blocks(cp,mp;band_rings=4,l_tile=1,budget_bytes=1<<30,options...)
        @test smaller.blocks==larger.blocks==saved.blocks
        @test smaller.l_tile==larger.l_tile==4
        @test smaller.estimated_peak_bytes<=smaller.budget_bytes
        @test replanned.blocks!=saved.blocks
        @test replanned.l_tile!=saved.l_tile
        # Changing only memory availability also changes an automatic plan.
        automatic=plan_pixel_blocks(cp,mp;band_rings=8,l_tile=4,
                                    budget_bytes=smaller.estimated_peak_bytes,options...)
        more_memory=plan_pixel_blocks(cp,mp;band_rings=8,l_tile=4,budget_bytes=2<<30,options...)
        @test automatic.blocks==saved.blocks
        @test automatic.blocks!=more_memory.blocks
        @test restore_pixel_blocks(cp,mp,automatic.blocks,automatic.l_tile;
            budget_bytes=2<<30,options...).blocks==automatic.blocks
        @test_throws ArgumentError restore_pixel_blocks(cp,mp,saved.blocks,4;budget_bytes=smaller.estimated_peak_bytes-1,options...)
        @test_throws ArgumentError restore_pixel_blocks(cp,mp,saved.blocks[1:end-1],4;budget_bytes=2<<30,options...)
        for update in ((first_pixel=0,),(last_pixel=first(saved.blocks).last_pixel+1,),(last_ring=0,))
            broken=copy(saved.blocks);broken[1]=merge(broken[1],update)
            @test_throws ArgumentError restore_pixel_blocks(cp,mp,broken,4;budget_bytes=2<<30,options...)
        end
        @test_throws ArgumentError restore_pixel_blocks(cp,mp,saved.blocks,0;budget_bytes=2<<30,options...)
        @test_throws ArgumentError restore_pixel_blocks(cp,mp,saved.blocks,66;budget_bytes=2<<30,options...)
    end
end

@testset "saved plan metadata is verified without a write open" begin
    blocks=[[1,1,1,4],[2,3,5,768]]
    provenance=sprint(io->TOML.print(io,Dict("blocks"=>blocks,"settings"=>Dict("l_tile"=>4));sorted=true))
    path=joinpath(root,"metadata.h5")
    h5open(path,"w") do f
        attrs=HDF5.attributes(f)
        attrs["schema"]="Scanvolver.pointing_combined_hdf5.v1"
        attrs["provenance_toml"]=provenance;attrs["run_fingerprint"]=bytes2hex(sha256(provenance))
        f["pixel_blocks"]=permutedims(reduce(hcat,blocks))
        f["block_completed"]=zeros(UInt8,length(blocks))
    end
    before=bytes2hex(sha256(read(path)));saved=read_checkpoint_plan(path)
    @test saved.l_tile==4
    @test [[b.first_ring,b.last_ring,b.first_pixel,b.last_pixel] for b in saved.blocks]==blocks
    @test bytes2hex(sha256(read(path)))==before
    for kind in ("digest","layout","tile")
        copy=joinpath(root,kind*".h5");cp(path,copy;follow_symlinks=true)
        h5open(copy,"r+") do f
            if kind=="digest"
                HDF5.delete_attribute(f,"run_fingerprint")
                HDF5.attributes(f)["run_fingerprint"]="incorrect"
            elseif kind=="layout"
                f["pixel_blocks"][1,3]=2
            else
                changed=sprint(io->TOML.print(io,Dict("blocks"=>blocks,"settings"=>Dict("l_tile"=>0));sorted=true))
                HDF5.delete_attribute(f,"provenance_toml");HDF5.delete_attribute(f,"run_fingerprint")
                HDF5.attributes(f)["provenance_toml"]=changed
                HDF5.attributes(f)["run_fingerprint"]=bytes2hex(sha256(changed))
            end
        end
        before=bytes2hex(sha256(read(copy)))
        @test_throws ArgumentError read_checkpoint_plan(copy)
        @test bytes2hex(sha256(read(copy)))==before
    end
    @test_throws ArgumentError read_checkpoint_plan(joinpath(root,"missing.h5"))
end
