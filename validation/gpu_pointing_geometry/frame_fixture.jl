# Define a test sky with the same numerical coefficients in the requested frame.
# This is an explicit unit fixture, not a physical rotation of an Ecliptic sky.
using HDF5
function frame_fixture(inputs,output,frame)
    frame=="Ecliptic" && return inputs
    target=joinpath(output,"harmonics_"*frame)
    if !isdir(target)
        mkdir(target)
        h5open(joinpath(target,"sky_alm.h5"),"w") do f
            f["alm_teb"]=h5read(joinpath(inputs,"sky_alm.h5"),"alm_teb")
            HDF5.attributes(f)["coordinates"]=frame
            HDF5.attributes(f)["fixture"]=true
        end
        symlink(abspath(joinpath(inputs,"beam_alm.h5")),joinpath(target,"beam_alm.h5"))
    end
    target
end
