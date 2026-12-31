Changelog
=========

1.7.0rc1 (2026-12-31)
---------------------

**New features**

- :func:`~bayesianbandits.save_state` and
  :func:`~bayesianbandits.load_state` write a model's ``state_dict`` to a
  safetensors file and read it back, with the new ``safetensors`` extra.
  The file also holds what a program in another language needs to draw
  from the model. See :doc:`/howto/production` (#333, #342)
- A Go package loads the file that ``save_state`` writes and pulls from the
  agent without Python. See :doc:`/howto/go` (#343)

**Bug fixes**

- ``NormalInverseGammaRegressor`` computes the posterior rate from residuals
  to avoid loss of precision with large prior means or nearly collinear
  features (#332)
- ``LipschitzContextualAgent.pull_with_probabilities`` featurizes the batch
  once. Under ``ThompsonSampling`` a large batch was featurized again in
  pieces, which gave wrong probabilities for an ``arm_featurizer`` whose
  output for one context depends on the others (#338)
- ``ThompsonSampling``, ``UpperConfidenceBound`` and ``EpsilonGreedy`` no
  longer pull an arm whose score overflowed to NaN; it ranks last, as in a
  ``top_k`` slate. ``EXP3A`` no longer returns NaN probabilities when an
  arm's mean is NaN or infinite (#341)
- ``EmpiricalBayesDirichletClassifier`` no longer writes its tuned prior into
  the ``alphas`` dictionary it was given, which changed the prior of every
  other model built from that dictionary (#344)
- ``pull_with_probabilities`` gives a reward function of an arm that takes
  ``X`` every context. Under ``ThompsonSampling`` a large batch was passed in
  pieces, which gave wrong probabilities for a reward that compares contexts
  (#345)
- ``InformationDirectedSampling`` leaves out an arm whose reward is ``-inf``
  in every draw, like the other policies. It used to pull the first arm
  every time, even if that was the one ruled out (#348)
- ``EXP3A`` gives the right probabilities for slates of more than about 20
  arms. They were off by up to 1.5% for all 100 of 100 equal arms, and by 17%
  for all 200 of 200 (#351)

**Infrastructure**

- Test against scikit-learn 1.10.0 and Python 3.15, drop scikit-learn 1.6.1
  and Python 3.10, which is past its end of life. The minimums are now
  Python 3.11 and scikit-learn 1.7.2 (#346)
- Require SciPy 1.15. The package asked for 1.14, where importing it fails.
  The tests now also run on the oldest supported versions (#350)

1.6.0 (2026-12-20)
------------------

**New features**

- ``pull_with_probabilities`` on every agent and
  :class:`~bayesianbandits.AgentPipeline`, and ``select_with_probabilities``
  on every policy, return the selected arms with the
  ``(n_contexts, n_arms)`` distribution they were drawn from, for inverse
  propensity scoring and doubly-robust offline evaluation.
  ``ThompsonSampling`` estimates its probabilities from
  ``propensity_samples`` (default 10,000) extra posterior draws, through
  ``select_with_drawn_probabilities`` (#317, #318, #319, #320, #321, #322)
- ``pull_with_probabilities(..., top_k=k)`` returns each slate with the
  probability of each arm in each slot, shaped
  ``(n_contexts, min(k, n_arms), n_arms)``, for slate offline evaluation
  (#324, #326)
- ``state_dict`` and ``load_state_dict`` on every agent, estimator and
  pipeline save and restore the learned state as plain data, without
  pickle. To migrate a pickled model, unpickle it and save its
  ``state_dict``. See :doc:`/howto/production` (#312)

**Bug fixes**

- Unpickling an ``EmpiricalBayesNormalRegressor`` saved before 1.5.0
  raises ``ValueError`` asking for a refit. 1.5.0 changed its state, so
  such a pickle loaded but failed at the first ``update`` or
  ``state_dict`` (#329)
- ``top_k`` slates from ``ThompsonSampling``, ``UpperConfidenceBound`` and
  ``EpsilonGreedy`` come best first with ties to the lower arm index, so
  the first slot is the ``top_k=None`` pick. The order was unspecified and
  ties at the cut were broken arbitrarily (#323)
- ``pull`` raises ``ValueError`` for a ``top_k`` that is not a positive
  integer; ``top_k=-1`` returned every arm but the worst and ``top_k=0``
  empty slates (#326)

**Performance**

- Sparse-model solves skip right-hand sides that touch only never-observed
  features: 250 -> 68 ms for a 183-feature support covariance on a
  2^20-feature model (#322)
- ``UpperConfidenceBound`` computes its quantile with one partition, 3x
  faster at the default 1000 draws and bit-identical (#319)
- ``EpsilonGreedy`` draws its exploration arms in one vectorized call.
  Seeded selections differ from 1.5.0; the distribution is unchanged (#318)

**Infrastructure**

- The ``cholmod`` extra requires ``scikit-sparse`` 0.5.1, which fixes a
  memory leak in ``CholeskyFactor`` (#328)

1.5.0 (2026-10-21)
------------------

**Breaking changes**

- ``learning_rate`` is removed from every estimator. Forgetting on each
  ``partial_fit`` is now ``forgetting=``, which takes a rule:
  ``ExponentialForgetting(0.99)`` on the plain estimators,
  ``StabilizedForgetting(0.99)`` on the empirical Bayes ones. The numbers
  are unchanged, and pickles carrying ``learning_rate`` are converted on
  load. See :doc:`/howto/decay` (#303)
- ``decay`` is ``decay(forgetting=None, *, decay_rate=None, steps=1)`` on
  every estimator, arm, agent and pipeline. It no longer takes a context
  array (pass ``steps=``), ``decay_rate`` is keyword-only, and a call with
  neither raises. A custom learner used inside an ``Arm`` must accept the
  new signature (#302, #303)
- :class:`~bayesianbandits.ContextualAgent` and :class:`~bayesianbandits.Agent`
  require one learner per arm and raise from ``add_arm`` otherwise. Arms
  sharing a learner were sampled independently, discarding their
  correlation; use :class:`~bayesianbandits.LipschitzContextualAgent` to
  share a model (#267)
- :class:`~bayesianbandits.AgentPipeline` raises ``TypeError`` on a
  non-contextual ``Agent``, whose steps had nothing to transform and never
  ran. Use the agent directly (#291)
- :class:`~bayesianbandits.EmpiricalBayesNormalRegressor` regularizes the
  MacKay ``alpha`` update with a Gamma hyperprior, weighted by the new
  ``alpha_prior_strength`` (default ``0.2``; ``0.0`` restores the previous
  update). Learned alphas change under the default (#288)
- ``fit``'s first parameter is ``X`` on every estimator; it was ``X_fit`` on
  ``NormalRegressor`` and ``EmpiricalBayesNormalRegressor`` (#292)
- Seeded trajectories change under ``UpperConfidenceBound``, ``EXP3A``,
  ``EpsilonGreedy`` and joint ``sample``, since the new sampling routes
  consume randomness differently. Every distribution is unchanged (#258,
  #269)

**New features**

- The forgetting rules are public, each carrying its own ``rate``:
  :class:`~bayesianbandits.ExponentialForgetting`,
  :class:`~bayesianbandits.StabilizedForgetting`,
  :class:`~bayesianbandits.SiftForgetting`, and the new sparsity-preserving
  :class:`~bayesianbandits.FeatureWiseForgetting`. Pass a uniform rule to
  ``decay(rule, steps=)`` or any rule as an estimator's ``forgetting=``.
  See :doc:`/math/forgetting` (#300, #302, #303)
- :class:`~bayesianbandits.EmpiricalBayesGLM`: ``BayesianGLM`` with MacKay
  tuning of the prior precision. See :doc:`/math/glm-eb` (#283, #288)
- :class:`~bayesianbandits.InformationDirectedSampling`: variance-based
  IDS after Russo & Van Roy (2018), with ``top_k`` (#270)
- :class:`~bayesianbandits.DrawKind`: a policy declares the weakest draws
  it can consume through a ``consumes`` attribute, and the agent picks the
  cheapest exact sampling route. Custom policies default to ``JOINT`` (#270)
- ``sample_marginal`` and ``sample_reward_space`` on ``NormalRegressor``,
  ``NormalInverseGammaRegressor`` and ``BayesianGLM``: exact per-row and
  reward-space joint draws at a cost independent of the feature count
  (#258, #269)
- :func:`~bayesianbandits.memory_usage` on agents, arms, learners,
  pipelines and precision factors, reporting retained bytes by part (#271)
- ``BayesianGLM`` damps each IRLS step and raises ``ConvergenceWarning``
  when the iteration budget runs out short of the mode (#285)

**Bug fixes**

- ``EmpiricalBayesNormalRegressor``: the ``beta`` statistics ignored row
  weights, silently skipping the update under forgetting or
  ``sample_weight`` (#279); MacKay's ``gamma`` used the undecayed prior
  scalar, making EB a no-op on wide sparse designs (#275); ``coef_`` was
  not re-solved after a MacKay rescale (#277)
- ``LaplaceApproximator`` and ``RVGAApproximator`` reject ``n_iter <= 0``
  instead of returning the prior as a fitted posterior (#293)
- A ``partial_fit`` that raises mid-update no longer leaves the posterior
  half-advanced (#278, #281)
- Assigning ``agent.rng`` now reseeds every arm learner whose prior is
  already initialized, including one wrapped in a ``LearnerPipeline``, one
  passed to ``add_arm``, and the shared learner of
  ``LipschitzContextualAgent``. A ``Generator`` passed as an estimator's
  ``random_state`` is the generator it samples from; ``random_state_`` now
  only holds one derived from an ``int`` or ``None`` seed. Copies of a
  pickled agent reseeded differently replayed identical draws (#308, #311)

**Performance**

- Posterior sampling on ``NormalRegressor``, ``NormalInverseGammaRegressor``
  and ``BayesianGLM`` is faster, most of all for joint draws with many
  samples and on sparse models with many never-observed features (#265,
  #269, #273)
- ``UpperConfidenceBound``, ``EXP3A`` and ``EpsilonGreedy`` pull faster;
  ``ThompsonSampling`` is unchanged (#258, #260)
- ``InformationDirectedSampling.select`` is 50-100x faster with identical
  decisions (#270, #273)
- Dense ``partial_fit`` is faster, and no longer slows down under scipy
  1.18 (#297, #299)
- Sparse empirical Bayes ``partial_fit`` is faster (#276, #277, #283)
- Sparse models hold less memory in long-lived serving processes (#278,
  #290)

**Documentation**

- Notebook: :doc:`How do you pick a forgetting strategy?
  </notebooks/forgetting>` (#304)
- Math reference for :doc:`EmpiricalBayesGLM </math/glm-eb>` (#283) and
  :doc:`feature-wise forgetting </math/forgetting>` (#300)

**Infrastructure**

- Dependency bumps to clear Dependabot alerts: pillow, mistune, soupsieve
  (#257)

1.4.0 (2026-07-31)
------------------

**New features**

- Empirical Bayes Gamma regressor: Gamma-Poisson regressor with automatic
  prior tuning via the Negative Binomial marginal likelihood, using Minka's
  fixed-point EM with the generalized Newton update for the shape parameter.
  Stabilized forgetting re-injects the tuned prior after each decay step
  (#244)
- SIFt directional forgetting: forgets only in the excited directions of each
  batch, retaining full precision in unexcited directions. Guarantees an
  eigenvalue floor without artificial prior injection (Lai & Bernstein 2024)
  (#245)
- ``RVGAApproximator`` for ``BayesianGLM``: R-VGA posterior approximation that
  replaces Laplace's point-estimate curvature with expected curvature under
  the approximate posterior, correcting systematic bias for non-Gaussian
  likelihoods. Supports the exact log-link closed form, an analytical probit
  approximation, and Gauss-Hermite quadrature for the logit link, with
  minibatched updates for large sparse models (#254)

**Performance**

- Cache the precision Cholesky factor and thread it through posterior
  approximators to avoid redundant factorizations (#253)
- Reuse the ``dsymv`` result to optimize dense linear regression updates (#247)
- Drop a redundant O(p\ :sup:`2`) matvec in ``NormalInverseGammaRegressor._fit_helper``
  (#246)

**Documentation**

- Mathematical reference for forgetting strategies (exponential, stabilized
  Kulhavy-Zarrop, and directional SIFt), with expanded ``_forgetting.py``
  docstrings and cross-references from the normal and empirical-Bayes pages
  (#248)
- Gamma empirical-Bayes math reference page (#244)
- R-VGA GLM notebook and example demonstrating the expected-curvature
  approximation (#254)

**Infrastructure**

- Test against scikit-learn 1.9.0, drop 1.5.2 (#252)
- Dependency bumps for security advisories: urllib3 2.7.0 (#249), dev
  dependencies (#250), pytest 9.0.3 (#251)

1.3.0 (2026-03-28)
------------------

**New features**

- Empirical Bayes Dirichlet classifier with automatic prior tuning via
  Minka's fixed-point iteration for the Dirichlet-Multinomial marginal
  likelihood, with stabilized forgetting
- Empirical Bayes normal regressor with automatic hyperparameter tuning via
  MacKay's evidence maximization (#200)
- Kulhavy-Zarrop stabilized forgetting to prevent prior collapse under decay
  (#202)
- Takahashi recursion for efficient trace computation in sparse precision
  matrices (#204), with Cython implementation (#206)
- Sparse factor caching to avoid redundant factorizations (#198)
- ``rng`` property with setter for reseeding agents and pipelines after
  deserialization (#224)

**Performance**

- BLAS-level optimizations for NormalRegressor (#219), BayesianGLM IRLS (#218),
  and EmpiricalBayesNormalRegressor (#220)
- Refactored sparse factor classes for better performance and reuse (#213, #214)
- Benchmark suite with pytest-benchmark (#217, #219, #220, #221)
- Modernized Cython code with typed memoryviews (#212)

**Documentation**

- Complete documentation overhaul following Diataxis framework
- How-to guides: pipelines, decay, reward functions, delayed rewards,
  production deployment, sparse features
- Mathematical reference: NormalRegressor, NIG, empirical Bayes, Dirichlet EB,
  intercept-only models, GLM, exploration policies
- Explanation pages: "Knowledge Is Prediction" (worldview), "Separating
  Inference from Decisions" (decision theory)
- Comprehensive docstrings for all estimators, policies, agents, and arms
- Quick-start guide (#223)

**Infrastructure**

- Cross-platform wheel builds via cibuildwheel (Linux x86_64/aarch64, macOS
  arm64, Windows x86_64)
- Migrated from black + flake8 to ruff (#215)
- NumPy 2.0 dependency, scikit-sparse 0.5.0 (#188, #205)
- Pickling support fix for BayesianGLM (#196)
