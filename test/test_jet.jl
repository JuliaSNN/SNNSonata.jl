# Static analysis with JET. JET is a test dependency: failing to load it is a test failure,
# not a skip (a silent skip would hide the analysis on a new Julia version).
using JET

JET.test_package(SNNSonata; target_modules = (SNNSonata,))
