using Scanvolver,Falcons,Test,HDF5,TOML
const E=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
length(ARGS)==1 || error("usage: test_detector_pair_cache.jl PAIRED_TEST_OUTPUT")
root=abspath(only(ARGS));inputs=joinpath(root,"inputs")
@testset "default beam cache and explicit pair option validation" begin
    for T in (Float32,Float64),kind in ("none","ideal","mueller","fourier")
        cfg=h5open(joinpath(root,"$(kind)_qpair_Float64/maps.h5")) do f
            TOML.parse(read(HDF5.attributes(f)["provenance_toml"]))["config"]
        end
        delete!(cfg["convolution"],"detector_pair")
        cp=ConvolutionParams(nside_output=2,lmax=6,lstop=6,bnmax=6,HWP=kind!="none",
            HWP_rpm=kind=="none" ? nothing : .47*60/(2pi))
        bank=E.StreamingBeamBank.H5BeamBank(joinpath(inputs,"beam_alm.h5"),6)
        cache=E.StreamingBeamBank.PreparedBeamCache(bank,cp,cfg;precision=T)
        @test cache.pair_mode===:none
        actual=E.StreamingBeamBank.get_beam!(cache,1)
        @test E.StreamingBeamBank.get_beam!(cache,1)===actual
        @test cache.reads==1 && cache.hits==1
        raw=permutedims(h5read(bank.path,"blm_teb")[:,:,1],(2,1))
        expected=E.PointingHWPConfig.prepare_detector_beam(cp,[raw],cfg;precision=T)
        a=kind=="none" ? [actual] : actual.components
        b=kind=="none" ? [expected] : expected.components
        @test all(blm_slice(x,l)==blm_slice(y,l) for (x,y) in zip(a,b) for l in 0:6)
        uncached=E.StreamingBeamBank.PreparedBeamCache(bank,cp,cfg;precision=T,budget=0)
        E.StreamingBeamBank.get_beam!(uncached,1);E.StreamingBeamBank.get_beam!(uncached,1)
        @test uncached.reads==2 && isempty(uncached.values)
        @test_throws ArgumentError E.StreamingBeamBank.get_pair_beams!(cache,1)
        cfg["convolution"]["detector_pair"]="unknown"
        @test_throws ArgumentError E.StreamingBeamBank.PreparedBeamCache(bank,cp,cfg;precision=T)
    end
end

@testset "uncached pairs and exact-zero channel masks" begin
    for T in (Float32,Float64),kind in ("none","ideal","mueller","fourier"),mode in ("qpair","upair")
        cfg=h5open(joinpath(root,"$(kind)_qpair_Float64/maps.h5")) do f
            TOML.parse(read(HDF5.attributes(f)["provenance_toml"]))["config"]
        end
        cfg["convolution"]["detector_pair"]=mode
        cp=ConvolutionParams(nside_output=2,lmax=6,lstop=6,bnmax=6,HWP=kind!="none",
            HWP_rpm=kind=="none" ? nothing : .47*60/(2pi))
        bank=E.StreamingBeamBank.H5BeamBank(joinpath(inputs,"beam_alm.h5"),6)
        cache=E.StreamingBeamBank.PreparedBeamCache(bank,cp,cfg;precision=T,budget=0)
        a=E.StreamingBeamBank.get_pair_beams!(cache,1)
        b=E.StreamingBeamBank.get_pair_beams!(cache,1)
        @test cache.reads==2 && isempty(cache.values)
        @test a.intensity_active==b.intensity_active && a.polarization_active==b.polarization_active
        modes=kind=="none" ? [:constant] : a.intensity.modes
        @test length(modes)==length(a.intensity_active)==length(a.polarization_active)
        if kind=="ideal"
            @test modes==[:constant,:cos4,:sin4]
            @test a.intensity_active==[true,false,false]
            @test a.polarization_active==[false,true,true]
        elseif kind=="none"
            @test a.intensity_active==a.polarization_active==[true]
        end
    end
end
