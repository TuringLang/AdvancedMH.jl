@testset "emcee.jl" begin
    @testset "example" begin
        @testset "untransformed space" begin
            # define model
            function logprob(θ)
                s, m = θ
                s > 0 || return -Inf

                mdist = Normal(0, sqrt(s))
                obsdist = Normal(m, sqrt(s))

                return logpdf(InverseGamma(2, 3), s) + logpdf(mdist, m) +
                    logpdf(obsdist, 1.5) + logpdf(obsdist, 2.0)
            end
            model = DensityModel(logprob)

            # perform stretch move and sample from prior in initial step
            Random.seed!(100)
            sampler = Ensemble(1_000, StretchProposal([InverseGamma(2, 3), Normal(0, 1)]))

            chain = sample(model, sampler, 1_000;
                           param_names = ["s", "m"], chain_type = AbstractMCMC.SamplingOutput, progress=false)
            @test chain isa AbstractMCMC.SamplingOutput
            @test chain.iterations == 1:1_000
            @test mean(draw -> draw.params[1], Iterators.flatten(chain.samples)) ≈ 49 / 24 atol = 0.1
            @test mean(draw -> draw.params[2], Iterators.flatten(chain.samples)) ≈ 7 / 6 atol = 0.1

            chain2 = sample(
                model,
                sampler,
                1_000;
                param_names = ["s", "m"],
                chain_type = AbstractMCMC.SamplingOutput,
                discard_initial=25,
                thinning=4,
                progress=false
            )
            @test chain2 isa AbstractMCMC.SamplingOutput
            @test chain2.iterations == range(26; step=4, length=1_000)
            @test mean(draw -> draw.params[1], Iterators.flatten(chain2.samples)) ≈ 49 / 24 atol = 0.1
            @test mean(draw -> draw.params[2], Iterators.flatten(chain2.samples)) ≈ 7 / 6 atol = 0.1
        end

        @testset "transformed space" begin
            # define model
            function logprob(θ)
                logs, m = θ
                s = exp(logs)
                sqrts = sqrt(s)

                mdist = Normal(0, sqrts)
                obsdist = Normal(m, sqrts)

                return logpdf(InverseGamma(2, 3), s) + logpdf(mdist, m) +
                    logpdf(obsdist, 1.5) + logpdf(obsdist, 2.0) + logs
            end
            model = DensityModel(logprob)

            # perform stretch move and sample from normal distribution in initial step
            Random.seed!(100)
            sampler = Ensemble(1_000, StretchProposal(MvNormal(zeros(2), I)))
            chain = sample(model, sampler, 1_000;
                           param_names = ["logs", "m"], chain_type = AbstractMCMC.SamplingOutput, progress=false)
            @test chain isa AbstractMCMC.SamplingOutput
            @test chain.iterations == 1:1_000
            @test mean(draw -> exp(draw.params[1]), Iterators.flatten(chain.samples)) ≈ 49 / 24 atol = 0.1
            @test mean(draw -> draw.params[2], Iterators.flatten(chain.samples)) ≈ 7 / 6 atol = 0.1
        end
    end

    @testset "resume" begin
        model = DensityModel(x -> -sum(abs2, x) / 2)
        sampler = Ensemble(4, StretchProposal(MvNormal(zeros(2), I)))
        output = sample(model, sampler, MCMCSerial(), 5, 2;
                        chain_type=AbstractMCMC.SamplingOutput, save_state=true, progress=false)
        @test size(output.samples) == (5, 2)
        @test all(output.sampler_states[c][w].params === output.samples[end, c][w].params
                  for c = 1:2, w = 1:4)
        resumed = sample(model, sampler, MCMCSerial(), 5, 2; initial_state=output.sampler_states,
                         chain_type=AbstractMCMC.SamplingOutput, progress=false)
        @test size(resumed.samples) == (5, 2)
    end
end
