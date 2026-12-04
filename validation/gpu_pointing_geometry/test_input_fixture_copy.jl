using HDF5,SHA,Test
include("input_fixture_copy.jl")
source,output=ARGS
names=("sky_alm.h5","beam_alm.h5")
@testset "mutation fixtures copied from existing symlinks preserve the source" begin
    # Exercise the actual pre-existing alias directory that exposed the bug;
    # this test creates no new symlinks and never modifies the source files.
    before=Dict(name=>sha256(read(joinpath(source,name))) for name in names)
    @test all(islink(joinpath(source,name)) for name in names)
    independent=copy_harmonic_fixture(source,output)
    for name in names
        path=joinpath(independent,name)
        @test !islink(path)
        @test sha256(read(path))==before[name]
        h5open(path,"r+") do f
            key=name=="sky_alm.h5" ? "alm_teb" : "blm_teb"
            values=read(f[key]);values[1,1,1]+=1e-9;f[key][:,:,:]=values
        end
        @test sha256(read(path))!=before[name]
        @test sha256(read(joinpath(source,name)))==before[name]
    end
    @test_throws ArgumentError copy_harmonic_fixture(source,output)
end
