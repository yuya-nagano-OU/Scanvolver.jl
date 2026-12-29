@testset "Signal gain configuration and mission time" begin
    cfg=Dict{String,Any}(
        "scan"=>Dict("sampling_rate_hz"=>2.,"start_time_simulation_s"=>100.),
        "convolution"=>Dict("detector_pair"=>"qpair"),
        "detector"=>[Dict{String,Any}("name"=>"pair","start_time_s"=>125.,"duration_s"=>100.)],
        "systematics"=>Dict{String,Any}("gain_error"=>Dict{String,Any}(
            "offset"=>.01,"amplitude"=>.02,"frequency_hz"=>.1,"phase_rad"=>.2,
            "drift_per_s"=>.0001,"plus"=>Dict("offset"=>.03),"minus"=>Dict("offset"=>-.01))))
    model=only(Scanvolver._on_the_fly_gain_errors(cfg))
    @test isbitstype(typeof(model))
    @test Scanvolver._gain_has_difference(model)
    for sample in (1,2,20,100)
        t=25+(sample-1)/2
        expected=1+.01+.0001t+.02sin(2pi*.1t+.2)
        mean,difference=Scanvolver._gain_sample_weights(model,sample)
        @test mean≈expected atol=2e-15
        @test difference≈.02 atol=1e-15
    end
    part=deepcopy(cfg);part["detector"][1]["start_time_s"]+=10.
    @test Scanvolver._gain_sample_weights(only(Scanvolver._on_the_fly_gain_errors(part)),1)==
        Scanvolver._gain_sample_weights(model,21)
    bad=deepcopy(cfg);bad["systematics"]["gain_error"]["plus"]["offset"]=-2.
    @test_throws ArgumentError Scanvolver._on_the_fly_gain_errors(bad)
    bad=deepcopy(cfg);bad["systematics"]["gain_error"]["frequency_hz"]=0.
    @test_throws ArgumentError Scanvolver._on_the_fly_gain_errors(bad)
    bad=deepcopy(cfg);bad["convolution"]["detector_pair"]="none"
    @test_throws ArgumentError Scanvolver._on_the_fly_gain_errors(bad)
    bad=deepcopy(cfg);bad["systematics"]["gain_error"]["amp"]=.1
    @test_throws ArgumentError Scanvolver._on_the_fly_gain_errors(bad)
    zero=deepcopy(cfg);zero["systematics"]["gain_error"]=Dict()
    @test only(Scanvolver._on_the_fly_gain_errors(zero))===nothing
    @test Scanvolver._gain_sample_weights(nothing,12)==(1.,0.)
    @test Scanvolver._gain_sample_weights(nothing,12,true)==(0.,0.)
    @test Scanvolver._gain_sample_weights(model,1,true)[1]≈Scanvolver._gain_sample_weights(model,1)[1]-1
    signed_zero=deepcopy(cfg)
    signed_zero["systematics"]["gain_error"]=Dict("offset"=>.01,
        "plus"=>Dict("phase_rad"=>0.),"minus"=>Dict("phase_rad"=>-0.))
    @test !Scanvolver._gain_has_difference(only(Scanvolver._on_the_fly_gain_errors(signed_zero)))
    overrides=deepcopy(cfg)
    overrides["detector"][1]["gain_error"]=Dict("plus"=>Dict("amplitude"=>.04),"minus"=>Dict("offset"=>-.03))
    model2=only(Scanvolver._on_the_fly_gain_errors(overrides))
    @test model2.plus.offset==.03
    @test model2.plus.amplitude==.04
    @test model2.minus.offset==-.03
    @test model2.minus.amplitude==.02
    @test model2.plus.frequency_hz==.1
    @test model2.minus.frequency_hz==.1
    common=deepcopy(cfg);common["systematics"]["gain_error"]=Dict("offset"=>.02)
    @test Scanvolver._gain_sample_weights(only(Scanvolver._on_the_fly_gain_errors(common)),12)==(1.02,0.)
end
