# Every ```julia block of README.md and of docs/src/*.md (plain blocks only;
# @example and jldoctest blocks are run by the docs build), and every
# examples that need no data, runs without error in a fresh Julia process.
#
# The subprocess uses the active project: the package directory when the tests
# are run with `julia --project test/runtests.jl`, the test environment under
# `Pkg.test`. Both contain SNNSonata and its dependencies.

const PKGDIR = pkgdir(SNNSonata)

# Contents of the blocks opened by a line that is exactly ```julia.
function julia_blocks(path::AbstractString)
    blocks = String[]
    current = nothing
    for line in eachline(path)
        if current === nothing
            rstrip(line) == "```julia" && (current = String[])
        elseif startswith(lstrip(line), "```")
            push!(blocks, join(current, "\n"))
            current = nothing
        else
            push!(current, line)
        end
    end
    return blocks
end

# Run a script in a fresh process from `dir`; on failure print its output.
function runs(script::AbstractString, dir::AbstractString, args::AbstractString...)
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $script $args`
    out = IOBuffer()
    ok = success(pipeline(setenv(cmd, ENV; dir); stdout = out, stderr = out))
    ok || println(String(take!(out)))
    return ok
end

docs = joinpath(PKGDIR, "docs", "src")
sources = [joinpath(PKGDIR, "README.md");
           sort!(filter(endswith(".md"), readdir(docs; join = true)))]
sandbox = mktempdir()
nblocks = 0
for src in sources, (i, code) in enumerate(julia_blocks(src))
    # the installation line needs the registry; it is not an example
    occursin("Pkg.add(", code) && continue
    file = joinpath(sandbox, "$(basename(src))_block$i.jl")
    write(file, code)
    global nblocks += 1
    @testset "$(basename(src)) block $i" begin
        @test runs(file, sandbox)
    end
end
@test nblocks >= 1                                  # at least the README example

# Examples that run without data: the scripts that need a config or a mode argument (run_import.jl, compare_rates.jl,
# glif_memory_and_delays.jl) are run with their own arguments or by the tests of the import.
@testset "balanced_roundtrip.jl" begin
    @test runs(joinpath(PKGDIR, "examples", "balanced_roundtrip.jl"), sandbox)
end
@testset "run_import.jl --smoke" begin
    out = mkpath(joinpath(sandbox, "run_import_smoke"))
    @test runs(joinpath(PKGDIR, "examples", "run_import.jl"), sandbox, "--smoke", "--duration", "200", "--out", out,
               "--neurons-per-thread", "0")
    @test isfile(joinpath(out, "run.json")) && isfile(joinpath(out, "rates.tsv"))
end
