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

# Run `f` without log output (Logging is not a test dependency: its logger types are in
# Base.CoreLogging). Used where the expected logs are tested elsewhere.
quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
quiet_build(args...; kwargs...) = quiet(() -> build_network(args...; kwargs...))

# Spike trains of a population as `write_spikes` reads them: Float64 when SNNModels records them in
# Float64 (`spiketimes(Float64, pop)`), its default precision otherwise.
recorded_trains(pop) =
    hasmethod(SNNModels.spiketimes, Tuple{Type{Float64},typeof(pop)}) ?
    SNNModels.spiketimes(Float64, pop) : SNNModels.spiketimes(pop)

# Fixture generators (write SONATA files with HDF5.jl directly).
include("fixtures/small_circuit.jl")
include("fixtures/pointneurons300.jl")
include("fixtures/balanced_network.jl")
include("fixtures/glif_psc_network.jl")

@testset "SNNSonata.jl" begin
    @testset "types_table" include("test_types_table.jl")
    @testset "paths" include("test_paths.jl")
    @testset "circuit_config" include("test_circuit_config.jl")
    @testset "node_sets" include("test_node_sets.jl")
    @testset "spikes" include("test_spikes.jl")
    @testset "templates" include("test_templates.jl")
    @testset "serialization" include("test_serialization.jl")
    @testset "build" include("test_build.jl")
    @testset "pointneurons300" include("test_pointneurons300.jl")
    @testset "glif_psc" include("test_glif_psc.jl")
    @testset "export" include("test_export.jl")
    @testset "roundtrip" include("test_roundtrip.jl")
    @testset "validate" include("test_validate.jl")
    @testset "errors" include("test_errors.jl")
    @testset "silent losses" include("test_silent_losses.jl")
    @testset "real_example" include("test_real_example.jl")
    @testset "aqua" include("test_aqua.jl")
    @testset "jet" include("test_jet.jl")
    @testset "readme and examples" include("test_readme.jl")
end
