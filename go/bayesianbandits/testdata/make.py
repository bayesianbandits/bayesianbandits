"""Makes the agents that the examples in example_test.go load.

ads.safetensors is what the README's quickstart ends with. To make it again, follow
the README. tests/test_go_docs.py checks all three.
"""

import numpy as np

from bayesianbandits import (
    Agent,
    Arm,
    BayesianGLM,
    DirichletClassifier,
    FunctionArmFeaturizer,
    LipschitzContextualAgent,
    ThompsonSampling,
    save_state,
)


def prices():
    """Three prices share a model of the chance of a sale."""

    def features(customers, prices):
        out = np.zeros((len(customers), 3, len(prices)))
        for i, price in enumerate(prices):
            out[:, 0, i] = 1
            out[:, 1, i] = customers[:, 0]  # 1 for a student
            out[:, 2, i] = price / 10
        return out

    agent = LipschitzContextualAgent(
        [Arm(5.0), Arm(10.0), Arm(20.0)],
        ThompsonSampling(),
        arm_featurizer=FunctionArmFeaturizer(features),
        learner=BayesianGLM(link="logit"),
    )
    for student, price, sales in [
        (0, 5.0, [1, 1, 1, 0]),
        (0, 10.0, [1, 1, 0, 1]),
        (0, 20.0, [1, 0, 1, 0]),
        (1, 5.0, [1, 1, 0, 1, 1, 1, 0, 1]),
        (1, 10.0, [0, 1, 0, 0, 0, 0, 1, 0]),
        (1, 20.0, [0, 0, 0, 0, 0, 0, 0, 0]),
    ]:
        X = np.full((len(sales), 1), float(student))
        agent.select_for_update(price).update(X, np.array(sales, dtype=float))
    return agent


def layouts():
    """Two page layouts, and whether a customer bought 0, 1 or 2 items."""
    learners = [DirichletClassifier({0: 1, 1: 1, 2: 1}) for _ in range(2)]
    agent = Agent(
        [Arm("grid", learner=learners[0]), Arm("list", learner=learners[1])],
        ThompsonSampling(),
    )
    agent.select_for_update("grid").update(np.array([0, 0, 1, 2, 0, 1]))
    agent.select_for_update("list").update(np.array([0, 1, 0, 0, 1, 0]))
    return agent


if __name__ == "__main__":
    save_state(prices(), "prices.safetensors")
    save_state(layouts(), "layouts.safetensors")
