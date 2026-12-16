using Scanvolver,Falcons,HDF5,Test
source,output=ARGS;mkpath(output)
@testset "independent hit validation survives partial merge and rejects damaged shards" begin
    shards=String[]
    for rank in 0:1
        target=joinpath(output,"shard_$rank.h5");cp(source,target;follow_symlinks=true);push!(shards,target)
        h5open(target,"r+") do f
            flags=read(f["block_completed"])
            for i in eachindex(flags);flags[i]=UInt8((i-1)%2==rank);end
            f["block_completed"][:]=flags;f["run_state"][:]=UInt8[3]
        end
    end
    partial=joinpath(output,"partial")
    s=merge_pointing_hdf5(shards[1:1],partial;require_complete=false)
    @test !s["complete"]
    x=read_pointing_hdf5(joinpath(partial,"maps.h5");require_complete=false)
    @test count(==(1),x.block_hits_verified)==4
    s=merge_pointing_hdf5(shards,partial;resume=true)
    @test s["complete"]
    x=read_pointing_hdf5(joinpath(partial,"maps.h5"));y=read_pointing_hdf5(source)
    @test isequal(x.map,y.map) && x.hits==y.hits
    @test all(==(1),x.block_hits_verified)
    bad=joinpath(output,"unverified.h5");cp(shards[1],bad;follow_symlinks=true)
    h5open(bad,"r+") do f;f["block_hits_verified"][1]=UInt8(0);end
    @test_throws ArgumentError merge_pointing_hdf5([bad,shards[2]],joinpath(output,"bad_flag"))
    bad=joinpath(output,"dropped_hit.h5");cp(shards[1],bad;follow_symlinks=true)
    h5open(bad,"r+") do f;f["hits"][1,1]+=1;end
    @test_throws ArgumentError merge_pointing_hdf5([bad,shards[2]],joinpath(output,"bad_hits"))
end
