using Scanvolver,Falcons,HDF5,Test
parent,output=ARGS;mkpath(output)
shards=[joinpath(parent,"shard_$rank.h5") for rank in 0:1]
@testset "merge mode metadata is stable and validated on resume" begin
    partial=joinpath(output,"partial")
    merge_pointing_hdf5(shards[1:1],partial;require_complete=false)
    initial=read_pointing_hdf5(joinpath(partial,"maps.h5");require_complete=false)
    again=merge_pointing_hdf5(shards[1:1],partial;resume=true,require_complete=false)
    current=read_pointing_hdf5(joinpath(partial,"maps.h5");require_complete=false)
    @test !again["complete"] && again["resumed_blocks"]==4
    @test initial.detector_hwp_modes==current.detector_hwp_modes
    @test isequal(initial.map,current.map) && initial.hits==current.hits
    bad=joinpath(output,"mismatched");mkdir(bad)
    cp(joinpath(partial,"maps.h5"),joinpath(bad,"maps.h5");follow_symlinks=true)
    h5open(joinpath(bad,"maps.h5"),"r+") do f
        f["detector_hwp_modes"][:]=fill("invalid",length(current.detector_hwp_modes))
    end
    @test_throws ArgumentError merge_pointing_hdf5(shards,bad;resume=true)
    empty=joinpath(output,"legacy_empty");mkdir(empty)
    cp(joinpath(partial,"maps.h5"),joinpath(empty,"maps.h5");follow_symlinks=true)
    h5open(joinpath(empty,"maps.h5"),"r+") do f
        f["detector_hwp_modes"][:]=fill("",length(current.detector_hwp_modes))
        for name in ("block_completed","block_hits_verified","block_selected_hits","block_valid_pixels")
            d=f[name];d[:]=zero.(read(d));close(d)
        end
    end
    summary=merge_pointing_hdf5(shards,empty;resume=true)
    result=read_pointing_hdf5(joinpath(empty,"maps.h5"))
    @test summary["complete"] && summary["resumed_blocks"]==0
    @test result.detector_hwp_modes==current.detector_hwp_modes
    reference=read_pointing_hdf5(joinpath(parent,"partial/maps.h5"))
    @test isequal(result.map,reference.map) && result.hits==reference.hits
end
