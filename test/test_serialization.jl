# Tests of the exact snn:IF (de)serialisation used by model_template = "snn:IF".

using SNNModels
using JSON
using SNNSonata: _serialize_if, _deserialize_if

# Equality of every field of two parameter structs.
same_fields(a, b) = typeof(a) == typeof(b) &&
                    all(getfield(a, f) == getfield(b, f) for f in fieldnames(typeof(a)))

# Serialise, go through JSON text (as on disk), deserialise.
function json_round_trip(pop)
    text = JSON.json(_serialize_if(pop))
    return _deserialize_if(JSON.parse(text), Int(pop.N), "test.json")
end

const SYNAPSE_TYPES = (DoubleExpSynapse, SingleExpSynapse, CurrentSynapse,
                       DoubleExpCurrentSynapse, DeltaSynapse)

@testset "round trip: synapse types x float types" begin
    for FT in (Float32, Float64), S in SYNAPSE_TYPES
        synapse = S === DeltaSynapse ? DeltaSynapse() : S(; FT)
        param = IFParameter(; FT, C = 281.0, gl = 30.0, Vt = -51.3, Vr = -60.1, a = 0.1, b = 0.7, τw = 50.0)
        pop = IF(; N = 7, param, synapse, spike = PostSpike(; FT, τabs = 1.7), name = "E",
                 VFT = Vector{FT})
        pop.I .= FT(0.1)
        back = json_round_trip(pop)

        @test back.N == pop.N && back.name == pop.name
        @test eltype(back.v) == FT
        @test same_fields(back.param, pop.param)
        @test same_fields(back.synapse, pop.synapse)
        @test same_fields(back.spike, pop.spike)
        @test back.I == pop.I
    end
end

@testset "serialised layout" begin
    pop = IF(; N = 3, name = "X")
    d = _serialize_if(pop)
    @test d["snnsonata_schema"] == 1 && d["model"] == "IF" && d["float_type"] == "Float32"
    @test d["param"]["type"] == "IFParameter" && haskey(d["param"], "τm")
    @test d["synapse"]["type"] == "DoubleExpSynapse" && d["spike"]["type"] == "PostSpike"
    @test _serialize_if(IF(; N = 2, synapse = DeltaSynapse()))["synapse"] == Dict("type" => "DeltaSynapse")
end

@testset "export-side checks" begin
    pop = IF(; N = 3)
    pop.I .= [1.0, 2.0, 3.0]
    @test throws_with(() -> _serialize_if(pop), "heterogeneous")
    @test throws_with(() -> _serialize_if(IF(; N = 2, synapse = ReceptorSynapse())), "ReceptorSynapse")
end

@testset "strict import" begin
    good() = JSON.parse(JSON.json(_serialize_if(IF(; N = 2, name = "E"))))

    d = good(); d["extra"] = 1
    @test throws_with(() -> _deserialize_if(d, 2, "f.json"), "extra")
    d = good(); delete!(d["param"], "τm")
    @test throws_with(() -> _deserialize_if(d, 2, "f.json"), "τm")
    d = good(); d["param"]["extra_field"] = 1.0
    @test throws_with(() -> _deserialize_if(d, 2, "f.json"), "extra_field")
    d = good(); d["synapse"] = Dict("type" => "Unknown")
    @test throws_with(() -> _deserialize_if(d, 2, "f.json"), "Unknown")
    d = good(); d["snnsonata_schema"] = 2
    @test throws_with(() -> _deserialize_if(d, 2, "f.json"), "schema")
    # `true == 1` and `1.0 == 1` in Julia: only the integer 1 is accepted.
    for not_integer in (true, 1.0, "1")
        d = good(); d["snnsonata_schema"] = not_integer
        @test throws_with(() -> _deserialize_if(d, 2, "f.json"), "schema")
    end
    d = good(); d["float_type"] = "Float16"
    @test throws_with(() -> _deserialize_if(d, 2, "f.json"), "Float16")
    d = good(); d["param"]["C"] = "big"
    @test throws_with(() -> _deserialize_if(d, 2, "f.json"), "C")
    d = good(); d["spike"]["type"] = "Other"
    @test throws_with(() -> _deserialize_if(d, 2, "f.json"), "Other")
    d = good(); d["model"] = "AdEx"
    @test throws_with(() -> _deserialize_if(d, 2, "f.json"), "AdEx")
    @test throws_with(() -> _deserialize_if(Dict("a" => 1), 2, "f.json"), "f.json")
end
