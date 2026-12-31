Serving from Go
===============

Suppose we have four articles on our news site and we'd like to recommend two of
them to each reader. A click on ``travel`` earns us $4, whereas a click on
``elections`` earns us $0.80. We'd have to get five times as many clicks on
``elections`` to make the same amount of money!

Then again, ``travel`` takes 12 minutes to read and ``elections`` takes 3. Does
knowing that our reader is on a phone change which articles we'd like to recommend?

We'll set this up as a contextual multi-armed bandit problem, where the articles
are the *arms* and what we know about the reader is the *context*. Our Go server
will ask the *agent* to choose (or *pull*) two arms on each request. We'll use a
Python script to update the agent each night from the server's logs. This lets
us share a single agent across requests without running Python on the server.

The `Go quickstart
<https://github.com/bayesianbandits/bayesianbandits/tree/master/go/bayesianbandits#quickstart>`__
introduces the terminology we'll use here. If you already have a file saved from
Python, run the example below once, then skip ahead to :ref:`go-pipeline`.

Running the example
-------------------

You'll need Go 1.22+ and Python 3.11+ on Linux or macOS. We'll clone the repository
and install the Python dependencies in a virtual environment in the example directory.

.. code-block:: bash

   git clone https://github.com/bayesianbandits/bayesianbandits
   cd bayesianbandits/go/bayesianbandits/examples/server
   python3 -m venv venv
   venv/bin/pip install "bayesianbandits[safetensors]>=1.7.0rc1"

Since we don't have any data yet, we'll run ``learn.py`` without any arguments to
save the initial state of the agent to ``agent.safetensors``. The server in
``main.go`` loads this file on startup and logs to stdout, which we'll redirect to
``monday.log``.

.. code-block:: bash

   venv/bin/python learn.py
   go run . > monday.log

In another terminal, let's ask for recommendations for a reader on a phone who's
already seen ``travel``.

.. code-block:: bash

   curl -d '{"phone": true, "seen": ["travel"]}' localhost:8080/pick

.. code-block:: text

   {"articles":["recipes","football"],"id":"625361fea7255124"}

Let's simulate a click on one of the recommended articles. You may get a different
pair (though never ``travel``), so use the ``id`` and one of the articles from
*your* response.

.. code-block:: bash

   curl -d '{"id": "625361fea7255124", "article": "recipes"}' localhost:8080/click

For now, let's assume that everyone who was going to click on Monday's
recommendations did so on Monday. Back in the first terminal, stop the server
with Ctrl+C so we can update the agent from Monday's log and restart the server.

.. code-block:: bash

   venv/bin/python learn.py monday.log
   go run . > tuesday.log

.. code-block:: text

   readers: 1, clicks: 1

If ``learn.py`` reports ``clicks: 0``, check that both the ``id`` and the article
you sent to ``/click`` match the response from ``/pick``.

That's one iteration of the pull-update loop. In our example we pulled two arms
for one reader, observed a click on ``recipes`` and no click on ``football``, and
used both observations to update the agent. You can stop the server with Ctrl+C
while we look at how this works.

One learner for all four articles
---------------------------------

What, if anything, does a click on ``recipes`` tell us about the likelihood of a
click on ``travel``? If our readers are less inclined to click on long articles
when they're on their phones, we'd like to learn this from *all* the articles we
recommend.

A ``LipschitzContextualAgent`` lets us share a single *learner* across arms. To
estimate the probability of a click, the learner takes a row of numbers
(*features*) describing both the reader and the article. For a reader on a phone,
we have one row per article.

.. list-table::
   :header-rows: 1

   * -
     - is elections
     - is football
     - is recipes
     - is travel
     - minutes / 10
   * - ``elections``
     - 1
     - 0
     - 0
     - 0
     - 0.3
   * - ``football``
     - 0
     - 1
     - 0
     - 0
     - 0.2
   * - ``recipes``
     - 0
     - 0
     - 1
     - 0
     - 0.8
   * - ``travel``
     - 0
     - 0
     - 0
     - 1
     - 1.2

The first four columns give us a separate baseline click-through rate for each
article. The last column is the length of the article in minutes divided by 10
for readers on phones and 0 for readers on computers. We divide by 10 to put
the lengths on roughly the scale the learner expects. Since the articles share
this column, what we learn about the effect of article length from recommending
``recipes`` applies to ``travel`` as well.

In Python, the agent's ``arm_featurizer`` calls the following function to construct
these features for a batch of readers.

.. literalinclude:: ../../go/bayesianbandits/examples/server/learn.py
   :language: python
   :start-at: # The articles, and how many
   :end-before: # One learner for all

In Go, ``features`` takes one reader and the names of all the articles and returns
a ``Row`` for each article in the same order.

.. literalinclude:: ../../go/bayesianbandits/examples/server/main.go
   :language: go
   :start-after: // start types
   :end-before: // end types

.. literalinclude:: ../../go/bayesianbandits/examples/server/main.go
   :language: go
   :start-after: // start features
   :end-before: // end features

Since the list of articles comes from the saved agent, we may get an article we've
never seen in Go. Without the ``ok`` check, we'd get the zero value from the map
and put a 1 in column 0, the column for ``elections``.

What if we know about all the articles, but inadvertently use the column for
``football`` when constructing the features for ``recipes``? As far as the learner
is concerned, this is a perfectly valid row.

.. warning::

   We won't get an error if the features in Go and Python differ. The server will
   happily keep making recommendations, just not very good ones.

To catch this, ``learn.py`` writes example rows to ``examples.json``. We generate
the features for the same readers in Go and reject the new agent if the rows differ
by more than rounding error.

.. literalinclude:: ../../go/bayesianbandits/examples/server/main.go
   :language: go
   :start-after: // start check
   :end-before: // end check

A reader on a phone and one on a computer cover all our cases. In your own
application, pick examples that exercise every column and any special cases like
missing values.

What are we trying to maximize?
-------------------------------

Our *policy* (the rule for choosing arms) is Thompson sampling. If we were
maximizing clicks, we'd draw a plausible click-through rate for each article from
the learner and recommend the two with the highest draws.

However, we're interested in how much money we make each time we recommend an
article. A click on ``recipes`` is worth $2.50, so at a click-through rate of 20%
our expected revenue per impression is 0.20 × $2.50 = $0.50. We'll use a *reward
function* to convert each draw to expected revenue before the policy ranks the
articles.

.. literalinclude:: ../../go/bayesianbandits/examples/server/main.go
   :language: go
   :start-after: // start earnings
   :end-before: // end earnings

Note that ``clicks[i]`` is a slice of draws for ``names[i]``. If we drew 0.21,
0.35 and 0.18 for ``recipes``, we'd multiply all three by $2.50. If your Python
agent uses a ``reward_function`` or ``batch_reward_function``, this is where
you'd implement it in Go. See :doc:`reward-functions`.

Notice that we set the reward for articles the reader has already seen to
negative infinity. Thompson sampling will rank those articles last, but
**ranking an arm last doesn't exclude it**. If we pulled two arms with only
one unseen article left, we'd end up recommending an article the reader had
already seen. This is why ``choose`` first counts the unseen articles and
returns an error if there aren't enough to fill both positions.

If you're using ``EpsilonGreedy`` or ``EXP3A``, you'll also want to check the
articles you get back, since these policies can sample randomly from all arms.

Loading the agent
-----------------

``agent.safetensors`` contains the action tokens (our article names) and the
learner's state. We supply the same policy we used in ``learn.py``, along with our
``features`` and ``earnings`` functions.

.. literalinclude:: ../../go/bayesianbandits/examples/server/main.go
   :language: go
   :start-after: // start load
   :end-before: // end load

Note that ``WithReward`` returns a copy. If we stored ``next`` directly, we'd be
optimizing for clicks and could recommend articles the reader had already seen.

``main`` calls ``load`` on startup and once an hour thereafter. Swapping the
pointer lets in-flight requests finish with the previous agent while new requests
use the updated one. If a reload fails, the server logs the error and continues
serving the previous agent.

Choosing a slate
----------------

We'll use ``PullTopKWithProbabilities`` to pull a *slate* (an ordered set of
distinct arms) and get the probability of each article appearing in each position.

.. literalinclude:: ../../go/bayesianbandits/examples/server/main.go
   :language: go
   :start-after: // start choose
   :end-before: // end choose

We passed in a single reader, so ``slates[0]`` contains our two recommendations,
best first. Here's roughly what ``probabilities[0]`` looks like for our reader on a
phone who's already seen ``travel``, with columns in the order returned by
``Tokens()``.

.. list-table::
   :header-rows: 1

   * -
     - elections
     - football
     - recipes
     - travel
   * - first place
     - 0.05
     - 0.11
     - **0.84**
     - 0
   * - second place
     - 0.36
     - **0.55**
     - 0.09
     - 0

How is it that ``recipes`` already has an 84% chance of being shown first and a
9% chance of being shown second? We haven't observed a single click yet, but we
do know that a click on ``recipes`` is worth more than a click on either of the
other eligible articles.

If we recommend ``recipes`` followed by ``football``, ``choose`` returns the two
probabilities in bold. The 0.55 includes pulls where ``recipes`` didn't come first,
so multiplying 0.84 by 0.55 won't give us the probability of this particular slate.

Logging impressions and clicks
------------------------------

Notice that ``pick`` loads ``current`` just once. If we used one agent to pull the
arms and a newly loaded agent to look up the tokens, the columns could be in a
different order and we'd log the probabilities for the wrong articles.

.. literalinclude:: ../../go/bayesianbandits/examples/server/main.go
   :language: go
   :start-after: // start handlers
   :end-before: // end handlers

Here's what our two requests look like in ``monday.log``, omitting the timestamp
and log level.

.. code-block:: text

   {"msg":"shown","id":"625361fea7255124","reader":{"phone":true,"seen":["travel"]},"articles":["recipes","football"],"chances":[0.84,0.55]}
   {"msg":"clicked","id":"625361fea7255124","article":"recipes"}

We don't use ``chances`` to update the agent. Why bother logging them? These
probabilities, often called *propensities*, let us estimate how much we would have
earned using a different policy. See :doc:`/notebooks/offline-learning`.

Updating the agent
------------------

Now suppose we served ``recipes`` and ``football`` just before midnight on Monday
and our reader clicked on ``recipes`` just after midnight. If we only looked at
Monday's log, we'd update the agent with a 0 for both articles.

To allow for delayed clicks, ``learn.py`` takes the impressions from the *first*
log we pass it and looks for clicks in *all* the logs.

.. literalinclude:: ../../go/bayesianbandits/examples/server/learn.py
   :language: python
   :start-at: # One learner for all
   :end-before: # For two readers

Matching on both the request ID and the article gives us a 1 for ``recipes`` and a
0 for ``football``. Since we're learning click-through rates, we can change what a
click is worth at any time by changing the reward function.

In production, we'd wait until Tuesday night and run the following command
*in place of* the update with just ``monday.log``. If you ran the example at
the beginning of this guide, **skip this command** or you'll count Monday's
impressions twice.

.. code-block:: bash

   venv/bin/python learn.py monday.log tuesday.log

On Wednesday night we'd pass ``tuesday.log wednesday.log``. We read Tuesday's
log twice, first to pick up late clicks on Monday's recommendations and then
to update the agent with Tuesday's impressions. Each log is the first argument
to ``learn.py`` exactly once.

Checking Go against Python
--------------------------

Even in Python, we can pull twice for the same reader and get different
recommendations. We can, however, compare the probability of pulling each arm in Go
with the corresponding probability in Python.

``learn.py`` saves these probabilities in ``examples.json`` along with the
features. Since the Python agent doesn't use a reward function, we'll load the Go
agent without ``earnings`` for this test.

.. literalinclude:: ../../go/bayesianbandits/examples/server/python_test.go
   :language: go
   :start-at: // TestLikePython

.. code-block:: bash

   go test -run TestLikePython .

With 100,000 draws in each language, the two estimates are almost always within
0.01 of one another. If you consistently see larger differences, check the
features, the policy and its parameters, and any reward function.

To compare both positions in our slate, pass ``top_k=2`` to
``pull_with_probabilities`` in Python and use ``PullTopKWithProbabilities`` in Go.
Once we've checked that the tokens are in the same order, we can compare
``chances[0][place][i]`` in Python with ``probabilities[0][place][i]`` in Go.
The first index selects the reader, ``place`` is the position in the slate
(starting at 0), and ``i`` is the arm's index in ``agent.arms``. For example,
``recipes`` is the third arm in the table above, so its probability of being
shown first is at ``[0][0][2]`` in both results.

If we use ``earnings`` in Go, the Python agent's ``batch_reward_function``
needs to multiply each draw by the revenue per click and set all the draws
for any arm we're ruling out to negative infinity. To rule out ``travel``, the
fourth arm in our example, we'd set ``rewards[3] = -np.inf``.

.. _go-pipeline:

If somebody gave you a file
---------------------------

Start with the Python script that created your file. The `table in the README
<https://github.com/bayesianbandits/bayesianbandits/tree/master/go/bayesianbandits#if-somebody-gave-you-a-file>`__
tells you which Go function to use to load the agent. Figuring out which features
the learner gets can be a bit trickier, particularly if the script uses a
``LearnerPipeline`` to apply a series of
`scikit-learn <https://scikit-learn.org/stable/>`__ transformations.

For example, suppose we have a different agent that recommends ``football`` or
``recipes`` given a reader's age and country. The relevant part of the training
script might look something like this.

.. code-block:: python

   import pandas as pd
   from sklearn.compose import ColumnTransformer
   from sklearn.preprocessing import OneHotEncoder, StandardScaler
   from bayesianbandits import (
       Arm, ArmColumnFeaturizer, BayesianGLM, LearnerPipeline,
       LipschitzContextualAgent, ThompsonSampling,
   )

   known = pd.DataFrame({
       "age": [20, 30, 40, 50],
       "country": ["CA", "US", "US", "CA"],
       "article": ["football", "football", "recipes", "recipes"],
   })
   encode = ColumnTransformer([
       ("scale", StandardScaler(), ["age"]),
       ("onehot", OneHotEncoder(sparse_output=False), ["country", "article"]),
   ]).fit(known)

   agent = LipschitzContextualAgent(
       [Arm("football"), Arm("recipes")],
       ThompsonSampling(),
       arm_featurizer=ArmColumnFeaturizer("article"),
       learner=LearnerPipeline([("encode", encode)], BayesianGLM(link="logit")),
   )

   # ... and then it trains the agent, and saves it

**Work on a copy of the script** so you don't overwrite the file you were given.
Keep the code that constructs the agent and replace the training and saving code
with the following, using the ``agent.safetensors`` file for this two-article
example. The file we created for the server above has four articles, so it
won't load into this agent.

.. code-block:: python

   from bayesianbandits import load_state

   agent.load_state_dict(load_state("agent.safetensors"))

Let's see what the learner gets for a 25-year-old reader in the US. We'll generate
a row per arm and pass the rows through each step of the pipeline.

.. code-block:: python

   readers = pd.DataFrame({"age": [25], "country": ["US"]})
   rows = agent.arm_featurizer.transform(
       readers, action_tokens=[arm.action_token for arm in agent.arms]
   )
   for name, step in agent.learner.steps:
       rows = step.transform(rows)

   print(encode.get_feature_names_out())
   print(rows)

.. code-block:: text

   ['scale__age' 'onehot__country_CA' 'onehot__country_US'
    'onehot__article_football' 'onehot__article_recipes']
   [[-0.89442719  0.          1.          1.          0.        ]
    [-0.89442719  0.          1.          0.          1.        ]]

Each ``onehot`` column is 1 if the corresponding value is present and 0 otherwise.
Both rows have a 1 in the US column, but the first has a 1 for ``football`` and the
second for ``recipes``.

How did we get from 25 to -0.89442719? ``StandardScaler`` subtracts the mean age
and divides by the standard deviation, both of which it computed when we called
``fit(known)``.

.. code-block:: python

   scale = encode.named_transformers_["scale"]
   print(scale.mean_, scale.scale_)

.. code-block:: text

   [35.] [11.18033989]

Sure enough, (25 - 35) / 11.18 is approximately -0.894. Since we have the data
used to fit ``encode``, we can have our copy of the script write ``scale.mean_``,
``scale.scale_`` and the transformed rows for a few readers to a file. We can
then check our Go implementation against those rows just as we did with
``examples.json``. The mean and standard deviation can change each time we fit
the scaler, so it's worth saving them alongside the agent.

Using Gin
---------

If you're using `Gin <https://gin-gonic.com>`__, import it as ``gin`` and
rewrite ``pick`` to take a ``*gin.Context``. We can reuse ``choose`` as is.

.. code-block:: go

   func pick(c *gin.Context) {
       var r reader
       if err := c.ShouldBindJSON(&r); err != nil {
           c.String(http.StatusBadRequest, err.Error())
           return
       }
       shown, chances, err := choose(current.Load(), r, 2)
       if errors.Is(err, errTooFew) {
           c.String(http.StatusConflict, err.Error())
           return
       }
       if err != nil {
           slog.Error("pick", "error", err)
           c.String(http.StatusInternalServerError, "could not choose")
           return
       }
       id := fmt.Sprintf("%016x", rand.Uint64())
       slog.Info("shown", "id", id, "reader", r, "articles", shown, "chances", chances)
       c.JSON(http.StatusOK, gin.H{"id": id, "articles": shown})
   }

Replace the two calls to ``http.HandleFunc`` and the rest of ``main`` with the
following. We can wrap ``click`` with ``gin.WrapF`` and use ``gin.New()`` in
release mode to keep Gin's own messages out of the JSON log that ``learn.py``
reads.

.. code-block:: go

   gin.SetMode(gin.ReleaseMode) // or Gin writes lines of its own to our log
   router := gin.New()          // and gin.Default would too
   router.Use(gin.Recovery())
   router.POST("/pick", pick)
   router.POST("/click", gin.WrapF(click))
   server := http.Server{Addr: ":8080", Handler: router, ReadHeaderTimeout: 5 * time.Second}
   log.Fatal(server.ListenAndServe())


Where to go from here
---------------------

The `Go reference <https://pkg.go.dev/github.com/bayesianbandits/bayesianbandits/go/bayesianbandits>`__
has an example for each type of agent. For help choosing an agent and learner
in Python, see :doc:`/introduction`. For a comparison of the available policies,
see :doc:`/math/policies`.

If your readers' interests change over time, you may want to give less weight
to older observations. See :doc:`decay`.
