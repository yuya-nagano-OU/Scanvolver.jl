# Independent polarization-sign reference: uniform scan coverage and the
# ordinary single-detector mapmaker, without the grouped offset convention.
function _pair_physics_sky(lmax; intensity=true,polarization=true)
    a=zeros(ComplexF64,3,(lmax+1)*(lmax+2)÷2)
    for m in 0:lmax,l in m:lmax,s in 1:3
        (s==1 ? !intensity : (!polarization || l<2)) && continue
        j=m*(2lmax+1-m)÷2+l+1
        a[s,j]=complex(sin(.7l+.3m+s),m==0 ? 0 : cos(.2l-.4m+s))/(l+1)^2
    end
    a
end

function _pair_physics_rotate(b,delta)
    plus=.-(b[2,:].+im.*b[3,:]).*cis(2delta)
    minus=.-(b[2,:].-im.*b[3,:]).*cis(-2delta)
    out=copy(b)
    out[2,:].=.-(plus.+minus)./2
    out[3,:].=im.*(plus.-minus)./2
    out
end

@testset "pair U sign against independent single-detector mapmaker" begin
    if !CUDA.functional()
        @test_skip "CUDA is unavailable"
    else
        for kind in (:none,:ideal,:mueller)
            lmax=4;hwp=kind!==:none
            cp=ConvolutionParams(nside_output=1,lmax=lmax,lstop=lmax,bnmax=lmax,κ=2,
                numofsky=3,HWP=hwp,HWP_rpm=hwp ? 46 : nothing)
            sky_i=_pair_physics_sky(lmax;polarization=false)
            sky_p=_pair_physics_sky(lmax;intensity=false)
            alm=prepare_alm(cp,[sky_i,sky_p,sky_i+sky_p])
            beam=_pair_physics_sky(lmax)
            if !hwp
                # Physical-side pure helicity: E(l,2)=A, B(l,2)=iA.
                # This isolates the known -i analyzer phase without HWP.
                beam[2:3,:].=0
                for l in 2:lmax
                    j=2*(2lmax+1-2)÷2+l+1
                    beam[2,j]=complex(.3/(l+1),.1/(l+1))
                    beam[3,j]=im*beam[2,j]
                end
            end
            phi,theta,psi,eta=Float64[],Float64[],Float64[],Float64[]
            for ring in 1:3,ph in ring_geometry(cp,ring).phi_pixels,j in 0:15,k in 0:(hwp ? 15 : 0)
                push!(phi,ph);push!(theta,ring_geometry(cp,ring).theta)
                push!(psi,.11+2pi*j/16)
                hwp && push!(eta,.23+2pi*k/16)
            end
            buffer=hwp ? build_ring_scan_buffer(cp,phi,theta,psi;hwp_angle=eta) :
                         build_ring_scan_buffer(cp,phi,theta,psi)
            matrix=[1.0 .02 -.01 0; .03 .94 .04 0; -.02 .01 -.88 0; 0 0 0 -.9]
            response=kind===:mueller ? (;mueller=matrix) : (;)
            prepare(b;kwargs...)=hwp ? prepare_hwp_blm(cp,b;lowell_hwp=:full_sum,response...,kwargs...) :
                                      prepare_blm(cp,b;kwargs...)
            mktempdir() do dir
                common=(;beta_order=4,l_tile=3,rcond=1e-10,map_precision=Float64,reclaim_interval=0)
                paths=Dict{Symbol,String}()
                for (label,b) in ((:single,prepare(beam)),
                                 (:single45,prepare(_pair_physics_rotate(beam,pi/4))),
                                 (:qpair,prepare(beam;detector_pair=:qpair)),
                                 (:upair,prepare(beam;detector_pair=:upair)))
                    paths[label]=convolve_to_hdf5(cp,buffer,alm,b;
                        output_path=joinpath(dir,"$label.h5"),common...)
                end
                full(path,reader)=cat([reader(path,r) for r in 1:3]...;dims=4)
                single=full(paths[:single],read_ring_hdf5)
                single45=full(paths[:single45],read_ring_hdf5)
                q=full(paths[:qpair],read_group_ring_hdf5)
                u=full(paths[:upair],read_group_ring_hdf5)
                p0=complex.(single[2,1,2,:],single[2,1,3,:])
                p45=complex.(single45[2,1,2,:],single45[2,1,3,:])
                phase=hwp ? im : -im
                @test all(isfinite,q) && all(isfinite,u)
                @test maximum(abs,p0)>1e-4
                @test p45 ≈ phase.*p0 atol=2e-13 rtol=2e-12
                @test maximum(abs,p45+phase.*p0)>1e-4 # wrong-sign control
                @test q ≈ u atol=2e-13 rtol=2e-12
                @test q[2,:,2:3,:] ≈ single[2,:,2:3,:] atol=2e-13 rtol=2e-12
                @test q[1,:,1,:] ≈ single[1,:,1,:] atol=2e-13 rtol=2e-12
                @test maximum(abs,q[1,:,2:3,:])<2e-13
            end
        end
    end
end
