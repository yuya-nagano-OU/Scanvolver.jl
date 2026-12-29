@testset "Polarization angle error and direct beam perturbation" begin
    cfg=Dict{String,Any}(
        "systematics"=>Dict("polarization_angle_error"=>Dict{String,Any}("angle_rad"=>.01)),
        "detector"=>[Dict{String,Any}("name"=>"first"),Dict{String,Any}("name"=>"second",
            "polarization_angle_error"=>Dict("angle_rad"=>-.03))],
        "convolution"=>Dict{String,Any}())
    SV=Scanvolver
    @test SV._on_the_fly_polarization_angles(cfg)==[.01,-.03]
    @test !SV._polarization_angle_delta_output(cfg)
    beam=ComplexF64[1 2;3+im 4+2im;5+3im 6+4im]
    rotated=SV._polarization_angle_beam(beam,pi/4)
    @test rotated[1,:]==beam[1,:]
    @test rotated[2,:]≈-beam[3,:]
    @test rotated[3,:]≈beam[2,:]
    @test SV._polarization_angle_beam(beam,0.)===beam
    @test SV._polarization_angle_beam([1 2;3 4;5 6],pi/4)≈[1 2;-5 -6;3 4]
    @test eltype(SV._polarization_angle_beam(ComplexF32.(beam),.01))==ComplexF64
    @test SV._polarization_angle_beam(beam,.03;delta=true)≈SV._polarization_angle_beam(beam,.03)-beam atol=3e-15
    tiny=SV._polarization_angle_beam(ComplexF32.(beam),1e-10;delta=true)
    @test maximum(abs,tiny)>0
    @test all(iszero,tiny[1,:])
    @test all(iszero,SV._polarization_angle_beam(beam,0.;delta=true))
    @test SV._polarization_angle_beam(SV._polarization_angle_beam(beam,.17),-.17)≈beam
    bad=deepcopy(cfg);bad["systematics"]["polarization_angle_error"]["angle_rad"]=Inf
    @test_throws ArgumentError SV._on_the_fly_polarization_angles(bad)
    bad=deepcopy(cfg);bad["systematics"]["polarization_angle_error"]["plus"]=Dict()
    @test_throws ArgumentError SV._on_the_fly_polarization_angles(bad)
    bad=deepcopy(cfg);bad["convolution"]["polarization_angle_output"]="bad"
    @test_throws ArgumentError SV._polarization_angle_delta_output(bad)
end
