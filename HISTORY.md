# 0.9.0

  - Replace the MCMCChains extension with `AbstractMCMC.SamplingOutput`: pass `chain_type=AbstractMCMC.SamplingOutput` instead of `chain_type=MCMCChains.Chains`; requires Julia 1.10 and AbstractMCMC 5.17. For a single chain, `Chains(stack(d -> d.params, vec(output.samples); dims=1), first(output.samples).param_names)` builds an MCMCChains chain of the parameters ([#133](https://github.com/TuringLang/AdvancedMH.jl/pull/133)).
