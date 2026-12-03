# Test entry point of SNNSonata: one file per area, each in its own testset.
using SNNSonata
using Test

# Expect an ArgumentError whose message contains `pattern` (a string or a Regex).
function throws_with(f, pattern)
    err = try
        f()
        nothing
    catch e
        e
    end
    return err isa ArgumentError && occursin(pattern, err.msg)
end

# Fixture generators (write SONATA files with HDF5.jl directly).
include("fixtures/small_circuit.jl")
include("fixtures/pointneurons300.jl")

@testset "SNNSonata.jl" begin
    @testset "types_table" include("test_types_table.jl")
    @testset "paths" include("test_paths.jl")
    @testset "circuit_config" include("test_circuit_config.jl")
    @testset "node_sets" include("test_node_sets.jl")
    @testset "spikes" include("test_spikes.jl")
    @testset "pointneurons300" include("test_pointneurons300.jl")
    @testset "validate" include("test_validate.jl")
    @testset "aqua" include("test_aqua.jl")
    @testset "jet" include("test_jet.jl")
end
