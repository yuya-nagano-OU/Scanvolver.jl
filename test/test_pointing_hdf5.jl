using Test,Scanvolver,HDF5
@testset "Pointing reader commit markers and hyperslabs" begin
    mktempdir() do dir
        path=joinpath(dir,"partial.h5")
        h5open(path,"w") do f
            attributes(f)["schema"]="Scanvolver.pointing_combined_hdf5.v1"
            attributes(f)["provenance_toml"]="fixture = true"
            attributes(f)["run_fingerprint"]="fixture"
            f["run_state"]=UInt8[3];f["block_completed"]=UInt8[1,0]
            f["pixel_blocks"]=[1 1 1 6;2 2 7 12]
            f["map"]=fill(7.0,12,3,2);f["weighted_rhs"]=fill(1.0+2im,12,2,2)
            f["hits"]=ones(Int64,12,2)
            for name in ("detector_psi2_sum","detector_psi4_sum");f[name]=ones(ComplexF64,12,2);end
            for name in ("weight_sum","inverse_condition");f[name]=ones(12);end
            for name in ("h2","h4");f[name]=ones(ComplexF64,12);end
        end
        @test_throws ArgumentError read_pointing_hdf5(path)
        x=read_pointing_hdf5(path;pixels=5:8,skies=2:2,require_complete=false)
        @test size(x.map)==(4,3,1)
        @test x.committed_pixels==[true,true,false,false]
        @test all(==(7),x.map[1:2,:,:])
        @test all(isnan,x.map[3:4,:,:])
        @test all(iszero,x.hits[3:4,:])
        @test all(iszero,x.weighted_rhs[3:4,:,:])
        @test_throws ArgumentError read_pointing_hdf5(path;pixels=0:3,require_complete=false)
        h5open(path,"r+") do f;f["run_state"][:]=UInt8[1];end
        @test_throws ArgumentError read_pointing_hdf5(path)
        h5open(path,"r+") do f;f["block_completed"][:]=UInt8[1,1];end
        @test all(read_pointing_hdf5(path).committed_pixels)
        @test Base.get_extension(Scanvolver,:ScanvolverFalconsExt)===nothing
    end
end
