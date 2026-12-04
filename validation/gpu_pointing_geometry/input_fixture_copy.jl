"Copy writable harmonic fixtures as independent files, including symlink sources."
function copy_harmonic_fixture(source,output)
    ispath(output) && throw(ArgumentError("fixture output already exists"))
    mkpath(output)
    for name in ("sky_alm.h5","beam_alm.h5")
        src=joinpath(source,name);dest=joinpath(output,name)
        cp(src,dest;follow_symlinks=true)
        islink(dest) && error("writable fixture must be a regular independent file")
        a,b=stat(src),stat(dest)
        (a.device,a.inode)==(b.device,b.inode) && error("fixture aliases the source")
    end
    output
end
