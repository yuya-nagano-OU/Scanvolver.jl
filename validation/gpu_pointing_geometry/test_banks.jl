using Scanvolver,Falcons,HDF5,TOML,Test,CUDA,SHA
include("input_fixture_copy.jl")
ext=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
const BeamBank=ext.StreamingBeamBank;const SkyBank=ext.StreamingSkyBank
using .BeamBank,.SkyBank
config,inputs,output=ARGS;mkpath(output);cfg=TOML.parsefile(config)
cp0=ConvolutionParams(nside_output=32,lstart=0,lstop=64,lmax=64,numofsky=2,numofbeam=1,bnmax=4,κ=8)
@testset "bounded beam cache, frozen inputs and config" begin
    bank=H5BeamBank(joinpath(inputs,"beam_alm.h5"),64)
    @test bank.nbeam==2
    cache=PreparedBeamCache(bank,cp0,cfg;budget=1<<20)
    a=get_beam!(cache,1);get_beam!(cache,2);@test get_beam!(cache,1)===a
    @test cache.reads==2 && cache.hits==1
    @test cache.peak_bytes<=cache.budget
    one=PreparedBeamCache(bank,cp0,cfg;budget=Base.summarysize(a))
    get_beam!(one,1);get_beam!(one,2);get_beam!(one,1)
    @test one.reads==3 && length(one.values)==1
    @test_throws BoundsError get_beam!(cache,3)
    @test_throws ArgumentError PreparedBeamCache(bank,cp0,cfg;budget=-1)
    settings=(;band_rings=16,coverage_block=32,sky_batch_size=1,reclaim_per_band=false)
    cached=convolve_pointing_to_hdf5(cfg,inputs,joinpath(output,"cached");settings...,beam_cache_budget=1<<20)
    changed=deepcopy(cfg)
    callback=record->(changed["detector"][1]["weight"]=999.0)
    streamed=convolve_pointing_to_hdf5(changed,inputs,joinpath(output,"uncached");settings...,beam_cache_budget=0,progress_callback=callback)
    @test cached["complete"] && streamed["complete"]
    @test cached["run_fingerprint"]==streamed["run_fingerprint"]
    @test cached["beam_bank"]["hyperslab_reads"]==2
    @test streamed["beam_bank"]["peak_cached_object_bytes"]==0
    @test streamed["beam_bank"]["hyperslab_reads"]==17
    x=read_pointing_hdf5(joinpath(output,"cached/maps.h5"));y=read_pointing_hdf5(joinpath(output,"uncached/maps.h5"))
    @test x.detector_hwp_modes==["constant","constant"]
    @test isfinite.(x.map)==isfinite.(y.map)
    valid=isfinite.(x.map)
    @test maximum(abs.(x.map[valid]-y.map[valid]))/maximum(abs.(x.map[valid]))<1e-12
    @test x.hits==y.hits
    source_hashes=Dict(name=>sha256(read(joinpath(inputs,name))) for name in ("sky_alm.h5","beam_alm.h5"))
    owninputs=copy_harmonic_fixture(inputs,joinpath(output,"own_inputs"))
    beam=H5BeamBank(joinpath(owninputs,"beam_alm.h5"),64)
    sky=H5SkyBank(joinpath(owninputs,"sky_alm.h5"),64)
    c=PreparedBeamCache(beam,cp0,cfg;budget=1<<20);get_beam!(c,1)
    h5open(beam.path,"r+") do f
        values=f["blm_teb"][:,:,1];values[1,1]+=1e-9;f["blm_teb"][:,:,1]=values
    end
    @test_throws ArgumentError get_beam!(c,1)
    h5open(sky.path,"r+") do f
        values=f["alm_teb"][:,:,1];values[1,1]+=1e-9;f["alm_teb"][:,:,1]=values
    end
    @test_throws ArgumentError load_sky_batch(sky,ConvolutionParams(cp0;numofsky=1),1:1)
    for (name,digest) in source_hashes
        @test !islink(joinpath(owninputs,name))
        @test sha256(read(joinpath(inputs,name)))==digest
    end
    custom=deepcopy(cfg)
    for (k,v) in (("precession_angle_deg",37.5),("spin_angle_deg",57.5),("precession_period_min",192.348),("spin_rpm",.3))
        custom["scan"][k]=v
    end
    scan,inst=ext.GPUOnTheFly.scan_and_instrument(custom)
    @test scan.spin_sun_angle_rad==deg2rad(37.5)
    @test scan.spin_rate_hz==.3/60
    @test inst.spin_boresight_angle_rad==deg2rad(57.5)
    delete!(custom["scan"],"spin_rpm")
    @test_throws ArgumentError ext.GPUOnTheFly.observation(custom,custom["detector"][1])
end
println("Hyperslab beams, bounded LRU, input mutation rejection and config isolation passed")
