# Static analysis with JET. JET is tied to the compiler internals of each Julia
# minor version: if it cannot be loaded here, say so and skip (do not fail silently).
jet_loaded = try
    @eval using JET
    true
catch err
    @warn "JET cannot be loaded on Julia $VERSION: static analysis skipped" exception = err
    false
end

if jet_loaded
    JET.test_package(SNNSonata; target_modules = (SNNSonata,))
else
    @test_skip "JET.test_package(SNNSonata)"
end
