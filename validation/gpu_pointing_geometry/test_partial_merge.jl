using Scanvolver,Falcons,HDF5,TOML,Test
parent,output=ARGS;mkpath(output)
shards=[joinpath(parent,"parallel/gpu_0"),joinpath(parent,"parallel/gpu_1")]
@testset "partial merge, later completion and damaged records" begin
    target=joinpath(output,"partial")
    a=merge_pointing_hdf5(shards[1:1],target;require_complete=false)
    @test !a["complete"] && a["completed_blocks"]==4
    @test_throws ArgumentError read_pointing_hdf5(joinpath(target,"maps.h5"))
    partial=read_pointing_hdf5(joinpath(target,"maps.h5");require_complete=false)
    @test !all(partial.committed_pixels)
    @test all(isnan,partial.map[.!partial.committed_pixels,:,:])
    b=merge_pointing_hdf5(shards,target;resume=true)
    @test b["complete"] && b["resumed_blocks"]==4
    actual=read_pointing_hdf5(joinpath(target,"maps.h5"))
    expected=read_pointing_hdf5(joinpath(parent,"single/maps.h5"))
    @test actual.hits==expected.hits
    @test isequal(actual.map,read_pointing_hdf5(joinpath(parent,"parallel/maps.h5")).map)
    damaged=joinpath(output,"damaged.h5");cp(joinpath(shards[1],"maps.h5"),damaged;follow_symlinks=true)
    h5open(damaged,"r+") do f
        blocks=read(f["pixel_blocks"]);blocks[1,3]+=1;f["pixel_blocks"][:,:]=blocks
    end
    @test_throws ArgumentError merge_pointing_hdf5([damaged,joinpath(shards[2],"maps.h5")],joinpath(output,"bad_layout"))
    running=joinpath(output,"running.h5");cp(joinpath(shards[1],"maps.h5"),running;follow_symlinks=true)
    h5open(running,"r+") do f;f["run_state"][:]=UInt8[0];end
    @test_throws ArgumentError merge_pointing_hdf5([running,joinpath(shards[2],"maps.h5")],joinpath(output,"running_merge"))
end
