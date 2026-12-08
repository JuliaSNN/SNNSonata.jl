# Tests of the point-neuron templates (NEST / NEURON models approximated by SNNModels IF).

using SNNModels
using SNNSonata: _apply_template

const NEST_PARAMS = Dict("C_m" => 200.0, "tau_m" => 20.0, "E_L" => -65.0, "V_th" => -50.0,
                         "V_reset" => -60.0, "t_ref" => 3.0, "I_e" => 5.0,
                         "tau_syn_ex" => 4.0, "tau_syn_in" => 6.0)

# Apply a default template quietly (the approximation @info is tested separately).
apply(key, params; dt = 0.1) =
    _apply_template(default_templates()[key], key, params, dt, "pop")

@testset "table" begin
    t = default_templates()
    @test Set(keys(t)) == Set(["nest:iaf_psc_exp", "nest:iaf_psc_alpha", "nest:iaf_psc_delta",
                               "nrn:IntFire1"])
    # A fresh copy each call: user changes do not leak.
    delete!(t, "nrn:IntFire1")
    @test haskey(default_templates(), "nrn:IntFire1")
    @test occursin("CurrentSynapse", sprint(show, default_templates()["nest:iaf_psc_exp"]))
end

@testset "nest:iaf_psc_exp and iaf_psc_alpha" begin
    for key in ("nest:iaf_psc_exp", "nest:iaf_psc_alpha")
        r = @test_logs (:info, Regex("maps $key onto SNNModels IF.*no numerical equivalence")) apply(key, NEST_PARAMS)
        @test r.param.C ≈ 200 && r.param.τm ≈ 20 && r.param.El == -65
        @test r.param.Vt == -50 && r.param.Vr == -60
        @test r.synapse isa CurrentSynapse && r.synapse.τe == 4 && r.synapse.τi == 6
        @test r.spike.τabs == 3
        @test r.I == 5.0
        @test r.weight_scale == 1.0
    end

    # NEST defaults fill absent parameters (NEST documentation values).
    r = apply("nest:iaf_psc_exp", Dict{String,Float64}())
    @test r.param.C ≈ 250 && r.param.τm ≈ 10 && r.param.El == -70
    @test r.param.Vt == -55 && r.param.Vr == -70 && r.spike.τabs == 2
    @test r.synapse.τe == 2 && r.synapse.τi == 2 && r.I == 0
end

@testset "nest:iaf_psc_delta" begin
    params = Dict("C_m" => 100.0, "tau_m" => 10.0)
    r = apply("nest:iaf_psc_delta", params; dt = 0.25)
    @test r.synapse isa DeltaSynapse
    # A weight of w mV must give a jump of w mV: SNN weight = w * C / dt.
    @test r.weight_scale ≈ 100 / 0.25
end

@testset "nrn:IntFire1" begin
    r = apply("nrn:IntFire1", Dict("tau" => 20.0, "refrac" => 4.0); dt = 0.5)
    @test r.param.El == 0 && r.param.Vr == 0 && r.param.Vt == 1 && r.param.R == 1
    @test r.param.τm == 20 && r.spike.τabs == 4
    @test r.synapse isa DeltaSynapse
    @test r.weight_scale ≈ r.param.C / 0.5

    r = apply("nrn:IntFire1", Dict{String,Float64}())
    @test r.param.τm == 10 && r.spike.τabs == 5   # NEURON defaults (intfire1.mod)
end

@testset "unmapped parameters" begin
    # One warning per population listing every unmapped name.
    params = merge(NEST_PARAMS, Dict("V_m" => -70.0, "tau_minus" => 20.0))
    @test_logs (:warn, r"V_m.*tau_minus|tau_minus.*V_m") (:info,) apply("nest:iaf_psc_exp", params)
end

@testset "user template" begin
    template = PointNeuronTemplate(; synapse = SingleExpSynapse,
                                   params = Dict("tau" => (:neuron, :τm), "cap" => (:neuron, :C),
                                                 "te" => (:synapse, :τe), "bad" => (:other, :x)))
    r = _apply_template(template, "my:model", Dict("tau" => 12.0, "cap" => 120.0, "te" => 3.0),
                        0.1, "pop")
    @test r.synapse isa SingleExpSynapse && r.synapse.τe == 3 && r.param.τm ≈ 12
    @test r.weight_scale == 1.0
    @test occursin("3 parameters", sprint(show, PointNeuronTemplate(; synapse = DeltaSynapse,
        params = Dict("a" => (:neuron, :τm), "b" => (:neuron, :C), "c" => (:spike, :τabs)))))

    # An unknown component is reported when the parameter is used.
    @test throws_with(() -> _apply_template(template, "my:model", Dict("bad" => 1.0, "tau" => 10.0,
                                                                        "cap" => 100.0), 0.1, "pop"),
                      "component")
end
