# Tests of manifest expansion and path resolution.

using SNNSonata: _expand_manifest, _resolve_path

@testset "manifest expansion" begin
    # Both $NAME and ${NAME} forms, with chained variables.
    vars = _expand_manifest(Dict(
        "\$BASE" => "/data",
        "\$NET" => "\$BASE/network",
        "\$COMP" => "\${NET}_components",
    ))
    @test vars == Dict("BASE" => "/data", "NET" => "/data/network",
                       "COMP" => "/data/network_components")

    # Values without variables pass through; keys without a leading $ are accepted too.
    @test _expand_manifest(Dict("X" => "./x")) == Dict("X" => "./x")
    @test isempty(_expand_manifest(Dict{String,Any}()))

    # An undefined variable is named in the error.
    err = try
        _expand_manifest(Dict("\$A" => "\$MISSING/x"))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("MISSING", err.msg)

    # A cycle is detected instead of looping.
    err = try
        _expand_manifest(Dict("\$A" => "\$B", "\$B" => "\$A"))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("cycl", err.msg)

    # A non-string value is rejected.
    @test_throws ArgumentError _expand_manifest(Dict("\$A" => 1))
end

@testset "path resolution" begin
    vars = Dict("NET" => "./network")
    base = joinpath(mktempdir(), "cfg")

    # A relative path is joined to the directory of the config that contains it.
    @test _resolve_path("\$NET/nodes.h5", vars, base) == joinpath(base, "network", "nodes.h5")
    @test _resolve_path("../x.h5", Dict{String,String}(), base) == joinpath(dirname(base), "x.h5")

    # An absolute path is kept (normalised).
    absolute = joinpath(base, "a", "..", "b.h5")
    @test _resolve_path(absolute, vars, "/elsewhere") == normpath(absolute)

    # Undefined variables are errors here too.
    @test_throws ArgumentError _resolve_path("\$NOPE/x", vars, base)
end
