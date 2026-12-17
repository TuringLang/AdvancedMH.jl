using AdvancedMH
using AbstractMCMC
using DiffResults
using Distributions
using ForwardDiff
using StructArrays

using LogDensityProblems: LogDensityProblems
using LogDensityProblemsAD: LogDensityProblemsAD

using LinearAlgebra
using Random
using Test

include("util.jl")

@testset "AdvancedMH" begin
    # Set a seed
    Random.seed!(1234)

    # Generate a set of data from the posterior we want to estimate.
    data = rand(Normal(0, 1), 300)

    # Define the components of a basic model.
    insupport(θ) = θ[2] >= 0
    dist(θ) = Normal(θ[1], θ[2])
    density(θ) = insupport(θ) ? sum(logpdf.(dist(θ), data)) : -Inf

    # Construct a DensityModel.
    model = DensityModel(density)

    # `LogDensityModel`
    LogDensityProblems.logdensity(::typeof(density), θ) = density(θ)
    LogDensityProblems.dimension(::typeof(density)) = 2

    @testset "getparams/setparams!! (AbstractMCMC interface)" begin
        t1, _ = AbstractMCMC.step(Random.default_rng(), model, StaticMH([Normal(0, 1), Normal(0, 1)]))
        t2, _ = AbstractMCMC.step(Random.default_rng(), model, MALA(x -> MvNormal(x, I)); initial_params=ones(2))
        for t in [t1, t2]
            @test AbstractMCMC.getparams(model, t) == t.params
            
            new_transition = AbstractMCMC.setparams!!(model, t, AbstractMCMC.getparams(model, t))
            @test new_transition.lp == t.lp
            @test new_transition.accepted == t.accepted
            @test new_transition.params == t.params
            if hasfield(typeof(t), :gradient)
                @test new_transition.gradient == t.gradient
            end
            
            t_replaced = AbstractMCMC.setparams!!(model, t, [1.0, 2.0])
            @test t_replaced.params == [1.0, 2.0]
        end
    end

    @testset "AbstractMCMC.getstats" begin
        t1, _ = AbstractMCMC.step(Random.default_rng(), model, StaticMH([Normal(0, 1), Normal(0, 1)]))
        t2, _ = AbstractMCMC.step(Random.default_rng(), model, MALA(x -> MvNormal(x, I)); initial_params=ones(2))
        for t in [t1, t2]
            stats = AbstractMCMC.getstats(t)
            @test stats == (accepted = t.accepted,)
        end
    end

    @testset "StaticMH" begin
        # Set up our sampler with initial parameters.
        spl1 = StaticMH([Normal(0,1), Normal(0, 1)])
        spl2 = StaticMH(MvNormal(zeros(2), I))
        spl3 = StaticMH(2)

        # Sample from the posterior.
        chain1 = sample(model, spl1, 100000; chain_type=StructArray, param_names=["μ", "σ"], progress=false)
        chain2 = sample(model, spl2, 100000; chain_type=StructArray, param_names=["μ", "σ"], progress=false)
        chain3 = sample(model, spl3, 100000; chain_type=StructArray, param_names=["μ", "σ"], progress=false)

        # chn_mean ≈ dist_mean atol=atol_v
        @test mean(chain1.μ) ≈ 0.0 atol=0.1
        @test mean(chain1.σ) ≈ 1.0 atol=0.1
        @test mean(chain2.μ) ≈ 0.0 atol=0.1
        @test mean(chain2.σ) ≈ 1.0 atol=0.1
        @test mean(chain3.μ) ≈ 0.0 atol=0.1
        @test mean(chain3.σ) ≈ 1.0 atol=0.1
    end

    @testset "RandomWalk" begin
        # Set up our sampler with initial parameters.
        spl1 = RWMH([Normal(0,1), Normal(0, 1)])
        spl2 = RWMH(MvNormal(zeros(2), I))
        spl3 = RWMH(2)

        # Sample from the posterior.
        chain1 = sample(model, spl1, 100000; chain_type=StructArray, param_names=["μ", "σ"], progress=false)
        chain2 = sample(model, spl2, 100000; chain_type=StructArray, param_names=["μ", "σ"], progress=false)
        chain3 = sample(model, spl3, 200000; chain_type=StructArray, param_names=["μ", "σ"], progress=false)

        # chn_mean ≈ dist_mean atol=atol_v
        @test mean(chain1.μ) ≈ 0.0 atol=0.1
        @test mean(chain1.σ) ≈ 1.0 atol=0.1
        @test mean(chain2.μ) ≈ 0.0 atol=0.1
        @test mean(chain2.σ) ≈ 1.0 atol=0.1
        @test mean(chain3.μ) ≈ 0.0 atol=0.15
        @test mean(chain3.σ) ≈ 1.0 atol=0.1
    end

    @testset "parallel sampling" begin
        spl1 = StaticMH([Normal(0,1), Normal(0, 1)])

        chain1 = sample(model, spl1, MCMCDistributed(), 10000, 4;
                        param_names=["μ", "σ"], chain_type=AbstractMCMC.SamplingOutput, progress=false)
        @test size(chain1.samples) == (10000, 4)
        @test mean(map(draw -> draw.params[1], chain1.samples)) ≈ 0.0 atol = 0.1
        @test mean(map(draw -> draw.params[2], chain1.samples)) ≈ 1.0 atol = 0.1

        if VERSION >= v"1.3"
            chain2 = sample(model, spl1, MCMCThreads(), 10000, 4;
                            param_names=["μ", "σ"], chain_type=AbstractMCMC.SamplingOutput, progress=false)
            @test mean(map(draw -> draw.params[1], chain2.samples)) ≈ 0.0 atol = 0.1
            @test mean(map(draw -> draw.params[2], chain2.samples)) ≈ 1.0 atol = 0.1
        end
    end

    @testset "SamplingOutput" begin
        # Array of parameters
        chain1 = sample(
            model, StaticMH([Normal(0,1), Normal(0, 1)]), 10_000;
            param_names=["μ", "σ"], chain_type=AbstractMCMC.SamplingOutput, progress=false
        )
        @test chain1 isa AbstractMCMC.SamplingOutput
        @test chain1.iterations == 1:10_000
        @test mean(map(draw -> draw.params[1], chain1.samples)) ≈ 0.0 atol = 0.1
        @test mean(map(draw -> draw.params[2], chain1.samples)) ≈ 1.0 atol = 0.1

        chain1b = sample(
            model, StaticMH([Normal(0,1), Normal(0, 1)]), 10_000;
            param_names=["μ", "σ"], chain_type=AbstractMCMC.SamplingOutput, discard_initial=25, thinning=4,
            progress=false
        )
        @test chain1b isa AbstractMCMC.SamplingOutput
        @test chain1b.iterations == range(26; step=4, length=10_000)
        @test mean(map(draw -> draw.params[1], chain1b.samples)) ≈ 0.0 atol = 0.15
        @test mean(map(draw -> draw.params[2], chain1b.samples)) ≈ 1.0 atol = 0.1

        # NamedTuple of parameters
        chain2 = sample(
            model,
            MetropolisHastings(
                (μ = StaticProposal(Normal(0,1)), σ = StaticProposal(Normal(0, 1)))
            ), 10_000;
            chain_type=AbstractMCMC.SamplingOutput,
            progress=false
        )
        @test chain2 isa AbstractMCMC.SamplingOutput
        @test chain2.iterations == 1:10_000
        @test mean(map(draw -> draw.params.μ, chain2.samples)) ≈ 0.0 atol=0.1
        @test mean(map(draw -> draw.params.σ, chain2.samples)) ≈ 1.0 atol=0.1

        chain2b = sample(
            model,
            MetropolisHastings(
                (μ = StaticProposal(Normal(0,1)), σ = StaticProposal(Normal(0, 1)))
            ), 10_000;
            chain_type=AbstractMCMC.SamplingOutput, discard_initial=25, thinning=4,
            progress=false
        )
        @test chain2b isa AbstractMCMC.SamplingOutput
        @test chain2b.iterations == range(26; step=4, length=10_000)
        @test mean(map(draw -> draw.params.μ, chain2b.samples)) ≈ 0.0 atol=0.1
        @test mean(map(draw -> draw.params.σ, chain2b.samples)) ≈ 1.0 atol=0.1

        # Scalar parameter
        chain3 = sample(
            DensityModel(x -> loglikelihood(Normal(x, 1), data)),
            StaticMH(Normal(0, 1)), 10_000; param_names=["μ"], chain_type=AbstractMCMC.SamplingOutput,
            progress=false
        )
        @test chain3 isa AbstractMCMC.SamplingOutput
        @test chain3.iterations == 1:10_000
        @test mean(map(draw -> draw.params, chain3.samples)) ≈ 0.0 atol = 0.1
    end

    @testset "SamplingOutput contents and metadata" begin
        spl = StaticMH(Normal())
        for t in (
            AdvancedMH.Transition(2.0, -3.0, true),
            AdvancedMH.Transition([2.0], -3.0, false),
            AdvancedMH.GradientTransition([2.0], -3.0, [-2.0], true),
        )
            output = AbstractMCMC.bundle_samples([t], model, spl, t, AbstractMCMC.SamplingOutput; param_names=["lp"])
            @test output.samples[1, 1] == (params=t.params, param_names=[:lp], stats=(lp=-3.0, accepted=t.accepted))
            @test output.samples[1, 1].params === t.params
        end
        t = AdvancedMH.Transition((lp=[1.0, 2.0], accepted=3.0), -4.0, true)
        output = AbstractMCMC.bundle_samples([t], model, spl, t, AbstractMCMC.SamplingOutput)
        @test output.samples[1, 1].params === t.params
        @test output.samples[1, 1].param_names == [:lp, :accepted]
        @test output.samples[1, 1].stats == (lp=-4.0, accepted=true)
        named =
            AbstractMCMC.bundle_samples([t], model, spl, t, AbstractMCMC.SamplingOutput; param_names=["lp" "accepted"])
        @test named.samples[1, 1].param_names isa Vector{Symbol}
        @test named.samples[1, 1].param_names == [:lp, :accepted]
        @test_throws ArgumentError AbstractMCMC.bundle_samples(
            [t], model, spl, t, AbstractMCMC.SamplingOutput; param_names=[:x, :y],
        )
        @test_throws ArgumentError AbstractMCMC.bundle_samples(
            [t, AdvancedMH.Transition((x=[1.0, 2.0], y=3.0), -4.0, true)],
            model,
            spl,
            t,
            AbstractMCMC.SamplingOutput,
        )
        t = AdvancedMH.Transition([1.0, 2.0], -3.0, true)
        output = AbstractMCMC.bundle_samples([t, t], model, spl, t, AbstractMCMC.SamplingOutput)
        @test output.samples[1, 1].param_names == [:param_1, :param_2]
        @test output.samples[1, 1].param_names === output.samples[2, 1].param_names
        @test_throws ArgumentError("expected 2 parameter names, got 1") AbstractMCMC.bundle_samples(
            [t], model, spl, t, AbstractMCMC.SamplingOutput; param_names=[:x],
        )
        @test_throws ArgumentError AbstractMCMC.bundle_samples(
            [t, AdvancedMH.Transition([1.0], -1.0, false)],
            model,
            spl,
            t,
            AbstractMCMC.SamplingOutput,
        )

        scalar_model = DensityModel(x -> logpdf(Normal(), x))
        output = sample(
            MersenneTwister(43), scalar_model, spl, 3;
            chain_type=AbstractMCMC.SamplingOutput, discard_initial=2, thinning=3,
            save_state=true, progress=false,
        )
        raw = sample(MersenneTwister(43), scalar_model, spl, 9; progress=false)
        @test vec(output.samples) ==
              [(params=t.params, param_names=[:param_1], stats=(lp=t.lp, accepted=t.accepted)) for t in raw[3:3:9]]
        @test output.iterations == 3:3:9
        @test only(output.sampling_stats) isa AbstractMCMC.SamplingStats
        @test only(output.sampler_states).params == raw[end].params

        ensemble = Ensemble(2, StretchProposal(Normal()))
        walkers = [AdvancedMH.Transition([1.0], -1.0, true), AdvancedMH.Transition([2.0], -2.0, false)]
        output = AbstractMCMC.bundle_samples(
            [walkers, reverse(walkers)],
            model,
            ensemble,
            walkers,
            AbstractMCMC.SamplingOutput;
            param_names=[:x],
        )
        @test size(output.samples) == (2, 1)
        @test map(
            walkers -> map(draw -> only(draw.params), walkers),
            vec(output.samples),
        ) == [[1.0, 2.0], [2.0, 1.0]]
        @test map(walkers -> map(draw -> draw.stats.lp, walkers), vec(output.samples)) ==
              [[-1.0, -2.0], [-2.0, -1.0]]
        @test map(
            walkers -> map(draw -> draw.stats.accepted, walkers),
            vec(output.samples),
        ) == [[true, false], [false, true]]
        @test output.samples[1, 1][1].params === walkers[1].params
        @test output.samples[1, 1][1].param_names == [:x]
        @test all(
            draw -> draw.param_names === output.samples[1, 1][1].param_names,
            Iterators.flatten(output.samples),
        )
        default = AbstractMCMC.bundle_samples(
            [walkers, reverse(walkers)],
            model,
            ensemble,
            walkers,
            AbstractMCMC.SamplingOutput,
        )
        @test default.samples[1, 1][1].param_names == [:param_1]
        @test_throws ArgumentError("expected 1 parameter names, got 2") AbstractMCMC.bundle_samples(
            [walkers],
            model,
            ensemble,
            walkers,
            AbstractMCMC.SamplingOutput;
            param_names=[:x, :y],
        )
    end

    @testset "Proposal styles" begin
        m1 = DensityModel(x -> logpdf(Normal(x,1), 1.0))
        m2 = DensityModel(x -> logpdf(Normal(x[1], x[2]), 1.0))
        m3 = DensityModel(x -> logpdf(Normal(x.a, x.b), 1.0))
        m4 = DensityModel(x -> logpdf(Normal(x,1), 1.0))

        p1 = StaticProposal(Normal(0,1))
        p2 = StaticProposal([Normal(0,1), InverseGamma(2,3)])
        p3 = (a=StaticProposal(Normal(0,1)), b=StaticProposal(InverseGamma(2,3)))
        p4 = StaticProposal((x=1.0) -> Normal(x, 1))

        c1 = sample(m1, MetropolisHastings(p1), 100; chain_type=Vector{NamedTuple}, progress=false)
        c2 = sample(m2, MetropolisHastings(p2), 100; chain_type=Vector{NamedTuple}, progress=false)
        c3 = sample(m3, MetropolisHastings(p3), 100; chain_type=Vector{NamedTuple}, progress=false)
        c4 = sample(m4, MetropolisHastings(p4), 100; chain_type=Vector{NamedTuple}, progress=false)

        @test keys(c1[1]) == (:param_1, :lp)
        @test keys(c2[1]) == (:param_1, :param_2, :lp)
        @test keys(c3[1]) == (:a, :b, :lp)
        @test keys(c4[1]) == (:param_1, :lp)
    end

    @testset "Initial parameters" begin
        # Set up our sampler with initial parameters.
        spl1 = StaticMH([Normal(0,1), Normal(0, 1)])

        val = [0.4, 1.2]

        # Sample from the posterior.
        chain1 = sample(model, spl1, 10, initial_params = val, progress=false)

        @test chain1[1].params == val
    end

    @testset "symmetric proposals" begin
        # True distributions
        d1 = Normal(5, .7)

        # Model definition.
        m1 = DensityModel(x -> logpdf(d1, x))

        # Custom normal distribution without `logpdf` defined errors since the
        # acceptance probability cannot be computed
        p1 = RandomWalkProposal(CustomNormal())
        @test p1 isa RandomWalkProposal{false}
        @test_throws MethodError AdvancedMH.logratio_proposal_density(p1, randn(), randn())
        @test_throws MethodError sample(m1, MetropolisHastings(p1), 10, progress=false)

        p1 = StaticProposal(x -> CustomNormal(x))
        @test p1 isa StaticProposal{false}
        @test_throws MethodError AdvancedMH.logratio_proposal_density(p1, randn(), randn())
        @test_throws MethodError sample(m1, MetropolisHastings(p1), 10, progress=false)

        # If the proposal is declared to be symmetric, the log ratio of the proposal
        # density is not evaluated.
        p2 = SymmetricRandomWalkProposal(CustomNormal())
        @test p2 isa RandomWalkProposal{true}
        p2 = SymmetricStaticProposal(x -> CustomNormal(x))
        @test p2 isa StaticProposal{true}

        for p2 in (
            SymmetricRandomWalkProposal(CustomNormal()),
            SymmetricStaticProposal((x=0) -> CustomNormal(x)),
        )
            @test iszero(AdvancedMH.logratio_proposal_density(p2, randn(), randn()))
            @test iszero(AdvancedMH.logratio_proposal_density([p2], randn(1), randn(1)))
            @test iszero(AdvancedMH.logratio_proposal_density(
                (p2,), (randn(),), (randn(),)
            ))
            @test iszero(AdvancedMH.logratio_proposal_density(
                (; x=p2), (; x=randn()), (; x=randn())
            ))
            chain1 = sample(
                m1, MetropolisHastings(p2), 100000;
                chain_type=StructArray, param_names=["x"],
                progress=false
            )
            @test mean(chain1.x) ≈ mean(d1) atol=0.05
            @test std(chain1.x) ≈ std(d1) atol=0.05
        end

        # type inference checks (arrays of proposals are not guaranteed to be type stable)
        proposals = (
            StaticProposal(Normal()),
            StaticProposal(x -> Normal(x, 1)),
            StaticProposal{true}(Cauchy()),
            StaticProposal{true}(x -> Cauchy(x, 2)),
            RandomWalkProposal(Laplace()),
            RandomWalkProposal(x -> Laplace(x, 1)),
            RandomWalkProposal{true}(TDist(1)),
            RandomWalkProposal{true}(x -> TDist(1)),
        )
        states = randn(2)
        candidates = randn(2)
        for (p1, p2) in Iterators.product(proposals, proposals)
            val = AdvancedMH.logratio_proposal_density(p1, states[1], candidates[1]) +
                AdvancedMH.logratio_proposal_density(p2, states[2], candidates[2])
            @test AdvancedMH.logratio_proposal_density([p1, p2], states, candidates) ≈ val
            @test @inferred AdvancedMH.logratio_proposal_density(
                (p1, p2), (states[1], states[2]), (candidates[1], candidates[2])
            ) ≈ val
            @test @inferred AdvancedMH.logratio_proposal_density(
                (x=p1, y=p2), (y=states[2], x=states[1]), (x=candidates[1], y=candidates[2])
            ) ≈ val
        end
    end

    @testset "Varying dimension proposals" begin
        # Issue #120: proposals of varying dimensions can't be combined in a vector

        # Basic reproduce case from the issue: scalar + 2D multivariate
        m1 = DensityModel(x -> x[1] + x[2] + x[3])
        p1 = [StaticProposal(Normal()), RandomWalkProposal(MvNormal(zeros(2), I))]
        chain1 = sample(m1, MetropolisHastings(p1), 10; chain_type=Any, progress=false)
        @test length(chain1) == 10
        @test chain1[1].params isa AbstractVector
        @test length(chain1[1].params) == 3

        # Reversed order: 2D multivariate first, then scalar
        p2 = [StaticProposal(MvNormal(zeros(2), I)), RandomWalkProposal(Normal())]
        chain2 = sample(m1, MetropolisHastings(p2), 10; chain_type=Any, progress=false)
        @test length(chain2) == 10
        @test length(chain2[1].params) == 3

        # Multiple multivariate proposals: 2D + 3D
        m3 = DensityModel(x -> sum(x))
        p3 = [RandomWalkProposal(MvNormal(zeros(2), I)), RandomWalkProposal(MvNormal(zeros(3), I))]
        chain3 = sample(m3, MetropolisHastings(p3), 10; chain_type=Any, progress=false)
        @test length(chain3) == 10
        @test length(chain3[1].params) == 5

        # Backward compatibility: all scalar proposals still work
        m4 = DensityModel(x -> x[1] + x[2])
        p4 = [StaticProposal(Normal()), RandomWalkProposal(Normal())]
        chain4 = sample(m4, MetropolisHastings(p4), 100; chain_type=Any, progress=false)
        @test length(chain4) == 100
        @test length(chain4[1].params) == 2

        # With initial_params
        m5 = DensityModel(x -> x[1] + x[2] + x[3])
        p5 = [StaticProposal(Normal()), RandomWalkProposal(MvNormal(zeros(2), I))]
        chain5 = sample(m5, MetropolisHastings(p5), 10; chain_type=Any, initial_params=[1.0, 2.0, 3.0], progress=false)
        @test chain5[1].params == [1.0, 2.0, 3.0]

        # Single proposal in a vector should still produce a vector of params
        m6 = DensityModel(x -> x[1])
        p6 = [StaticProposal(Normal())]
        chain6 = sample(m6, MetropolisHastings(p6), 10; chain_type=Any, progress=false)
        @test length(chain6) == 10
        @test chain6[1].params isa AbstractVector
        @test length(chain6[1].params) == 1
    end

    @testset "MALA" begin
        @testset "basic" begin
            # Set up the sampler.
            σ² = 1e-3
            spl1 = MALA(x -> MvNormal((σ² / 2) .* x, σ² * I))

            # Without `initial_params` this should error.
            @test_throws ErrorException sample(
                model, spl1, 1000;
                chain_type=StructArray,
                param_names=["μ", "σ"],
                discard_initial=100,
                progress=false
            )

            # Sample from the posterior with initial parameters.
            chain1 = sample(
                model, spl1, 1000;
                initial_params=ones(2),
                chain_type=StructArray,
                param_names=["μ", "σ"],
                discard_initial=100,
                progress=false
            )

            @test mean(chain1.μ) ≈ 0.0 atol = 0.1
            @test mean(chain1.σ) ≈ 1.0 atol = 0.1

            @testset "LogDensityProblems interface" begin
                admodel = LogDensityProblemsAD.ADgradient(Val(:ForwardDiff), density)
                chain2 = sample(
                    admodel,
                    spl1,
                    1000;
                    initial_params=ones(2),
                    chain_type=StructArray,
                    param_names=["μ", "σ"],
                    discard_initial=100,
                    progress=false
                )

                @test mean(chain2.μ) ≈ 0.0 atol = 0.1
                @test mean(chain2.σ) ≈ 1.0 atol = 0.1
            end
        end

        @testset "issue #95" begin
            struct TheNormalLogDensity{M}
                A::M
            end

            # can do gradient
            LogDensityProblems.capabilities(::Type{<:TheNormalLogDensity}) = LogDensityProblems.LogDensityOrder{1}()

            LogDensityProblems.dimension(d::TheNormalLogDensity) = size(d.A, 1)
            LogDensityProblems.logdensity(d::TheNormalLogDensity, x) = -x' * d.A * x / 2

            function LogDensityProblems.logdensity_and_gradient(d::TheNormalLogDensity, x)
                return -x' * d.A * x / 2, -d.A * x
            end

            Σ = [1.5 0.35; 0.35 1.0]
            σ² = 0.5
            spl = AdvancedMH.MALA(g -> Distributions.MvNormal((σ² / 2) .* g, σ² * I))

            chain = sample(
                TheNormalLogDensity(inv(Σ)),
                spl,
                500000;
                initial_params=ones(2),
                progress=false
            )
            data = mapreduce(Base.Fix2(getproperty, :params), hcat, chain)
            Σ_est = cov(data, dims=2)

            @test mean(data, dims=2) ≈ zeros(2) atol = 0.1
            @test Σ ≈ Σ_est atol = 2e-1
        end
    end

    @testset "EMCEE" begin include("emcee.jl") end

    include("RobustAdaptiveMetropolis.jl")
end
