using Scanvolver,Falcons,HDF5,TOML,Test
include("frame_fixture.jl")
const Bank=Base.get_extension(Scanvolver,:ScanvolverFalconsExt).StreamingSkyBank
inputs,output=ARGS;mkpath(output)
@testset "sky frame metadata and explicit reinterpreted fixture" begin
    @test Bank.H5SkyBank(joinpath(inputs,"sky_alm.h5"),64;coordinates="Ecliptic").nsky==2
    @test_throws ArgumentError Bank.H5SkyBank(joinpath(inputs,"sky_alm.h5"),64;coordinates="Galactic")
    gal=frame_fixture(inputs,output,"Galactic")
    @test Bank.H5SkyBank(joinpath(gal,"sky_alm.h5"),64;coordinates="Galactic").nsky==2
    @test h5read(joinpath(gal,"sky_alm.h5"),"alm_teb")==h5read(joinpath(inputs,"sky_alm.h5"),"alm_teb")
end
