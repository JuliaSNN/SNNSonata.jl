# Test entry point of SNNSonata: one file per area, each in its own testset.
using SNNSonata
using Test

@testset "SNNSonata.jl" begin
    @testset "aqua" include("test_aqua.jl")
    @testset "jet" include("test_jet.jl")
end
