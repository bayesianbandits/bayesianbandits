"""Teaches the agent what the server's logs say, and saves it for the server.

python learn.py                 makes an agent that knows nothing yet
python learn.py yesterday.log   teaches it what happened yesterday
"""

import json
import os
import sys

import numpy as np

from bayesianbandits import (
    Arm,
    BayesianGLM,
    FunctionArmFeaturizer,
    LipschitzContextualAgent,
    ThompsonSampling,
    load_state,
    save_state,
)

# The articles, and how many minutes each takes to read.
# We'll use the order here to give each article its own column in Go as well.
MINUTES = {"elections": 3, "football": 2, "recipes": 8, "travel": 12}


def features(readers, articles):
    """Describes each article to the learner, for each reader.

    readers is a table with a row for each reader and one column: 1 for a phone, 0
    for a computer. The result is a stack of tables, out[reader, column, article].
    """
    out = np.zeros((len(readers), len(MINUTES) + 1, len(articles)))
    for i, article in enumerate(articles):
        # The first ":" selects all the readers. A 1 in the article's column
        # lets us learn a separate baseline click-through rate for each article.
        out[:, list(MINUTES).index(article), i] = 1
        # On phones, the last column is the reading time divided by 10.
        # On computers it's 0, regardless of the length of the article.
        out[:, len(MINUTES), i] = readers[:, 0] * MINUTES[article] / 10
    return out


# One learner for all articles, which learns the chance of a click.
# Since we use the same column for reading time across articles, a click on
# "recipes" on a phone can tell us something about "travel" as well.
agent = LipschitzContextualAgent(
    [Arm(article) for article in MINUTES],
    ThompsonSampling(),
    arm_featurizer=FunctionArmFeaturizer(features),
    learner=BayesianGLM(link="logit"),
)
if os.path.exists("agent.safetensors"):
    agent.load_state_dict(load_state("agent.safetensors"))  # pick up where we left off

# What was shown in the first log, and what was clicked in any of them. A click can
# easily come in just after midnight for an article we recommended the night
# before. We can use Tuesday's log to find those clicks without updating the
# agent with Tuesday's impressions until the next run.
shown, clicks = [], set()
for number, path in enumerate(sys.argv[1:]):
    with open(path) as log:
        for line in log:
            entry = json.loads(line)
            if entry["msg"] == "shown" and number == 0:
                shown.append(entry)
            elif entry["msg"] == "clicked":
                clicks.add((entry["id"], entry["article"]))

results = 0
for entry in shown:
    reader = np.array([[float(entry["reader"]["phone"])]])
    for article in entry["articles"]:
        # We recommended two articles under the same ID. If the reader
        # clicked just one, we'll get a 1 for that article and a 0 for the other.
        clicked = float((entry["id"], article) in clicks)
        agent.select_for_update(article).update(reader, np.array([clicked]))
        results += clicked
print(f"readers: {len(shown)}, clicks: {results:.0f}")

# For two readers, write down the features and the chances, for Go to compare with.
# We'll use more draws than the default so we can compare the probabilities
# of recommending each article to within about 0.01.
agent.policy = ThompsonSampling(propensity_samples=100_000)
examples = []
for phone in (False, True):
    reader = np.array([[float(phone)]])
    rows = agent.arm_featurizer.transform(reader, action_tokens=list(MINUTES))
    _, chances = agent.pull_with_probabilities(reader)
    examples.append(
        {
            "reader": {"phone": phone},
            "articles": list(MINUTES),
            "rows": rows.tolist(),  # one row per article, in the order above
            "chances": chances[0].tolist(),
        }
    )
with open("examples.json", "w") as file:
    json.dump(examples, file, indent=1)

# Since the server reads the agent first, we'll save it last so it won't
# load the new agent with the previous run's examples.
save_state(agent, "agent.safetensors")
