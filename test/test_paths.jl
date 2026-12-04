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

@testset "manifest cycles and size bound" begin
    # Self-reference that doubles at every pass: rejected as a cycle, not expanded.
    @test throws_with(() -> _expand_manifest(Dict("\$A" => "\$A\$A")), "cyclic: A -> A")

    # Plain self-reference and a two-variable cycle name the variables of the cycle.
    @test throws_with(() -> _expand_manifest(Dict("\$A" => "x/\${A}")), "A -> A")
    @test throws_with(() -> _expand_manifest(Dict("\$A" => "\$B/x", "\$B" => "\$A/y")),
                      r"cyclic: (A -> B -> A|B -> A -> B)")

    # A cycle reached through a non-cyclic variable is still found.
    @test throws_with(() -> _expand_manifest(Dict("\$C" => "\$A", "\$A" => "\$B", "\$B" => "\$A")),
                      "cyclic")

    # Acyclic but exponential: each level doubles the length; the cap stops it.
    doubling = Dict("\$V0" => repeat("x", 1024))
    for k in 1:10
        doubling["\$V$k"] = "\$V$(k-1)\$V$(k-1)"
    end
    @test throws_with(() -> _expand_manifest(doubling), "longer than")

    # Long but under the cap is fine.
    @test length(_expand_manifest(Dict("\$A" => repeat("y", 1000)))["A"]) == 1000

    # Many values, each under the per-value cap, can still add up to a lot of memory:
    # the total expanded length is capped too (300 copies of 60 kB > 16 MiB).
    many = Dict("\$V0" => repeat("z", 60_000))
    for k in 1:300
        many["\$V$k"] = "\$V0"
    end
    @test throws_with(() -> _expand_manifest(many), "in total")
end

@testset "manifest variable count bound" begin
    # A chain V1 -> V0, V2 -> V1, ... is expanded depth-first: its length is bounded so that
    # the recursion cannot overflow the stack. A chain of the maximal length works.
    limit = SNNSonata._MAX_MANIFEST_VARIABLES
    function chain(n)
        vars = Dict("\$V0" => "x")
        for k in 1:n-1
            vars["\$V$k"] = "\$V$(k-1)"
        end
        return vars
    end
    @test _expand_manifest(chain(limit))["V$(limit-1)"] == "x"

    # One variable more is an error, before any expansion (a 50000-variable chain used to
    # overflow the stack).
    @test throws_with(() -> _expand_manifest(chain(limit + 1)), "manifest variables")
    @test throws_with(() -> _expand_manifest(chain(50_000)), "at most $limit")
end

@testset "configdir built-in variable" begin
    config_path = joinpath(mktempdir(), "sub", "circuit_config.json")

    # ${configdir} and $configdir are the directory of the config file.
    vars = SNNSonata._manifest_of(Dict("manifest" => Dict("\$NET" => "\${configdir}/net")),
                                  config_path)
    @test vars["NET"] == joinpath(dirname(config_path), "net")
    @test vars["configdir"] == dirname(config_path)
    @test _resolve_path("\$configdir/x.h5", vars, "/elsewhere") ==
          joinpath(dirname(config_path), "x.h5")

    # A relative config path is made absolute first.
    rel = SNNSonata._manifest_of(Dict{String,Any}(), "cfg.json")
    @test rel["configdir"] == dirname(abspath("cfg.json"))

    # An explicit manifest entry wins.
    vars = SNNSonata._manifest_of(Dict("manifest" => Dict("\$configdir" => "/mine")), config_path)
    @test vars["configdir"] == "/mine"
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
