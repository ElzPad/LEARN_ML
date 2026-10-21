import numpy as np

def bellman_q_value(states: list, actions: list, transition_probs: dict, rewards: dict, policy: dict, gamma: float, theta: float = 1e-6) -> dict:
    """
    Compute Q^pi(s, a) for all state-action pairs
    based on the Bellman expectation equation for action-values.

    Args:
        states: List of state identifiers
        actions: List of action identifiers
        transition_probs: Dict mapping (s, a, s') -> P(s'|s,a)
        rewards: Dict mapping (s, a, s') -> R(s,a,s')
        policy: Dict mapping (s, a) -> pi(a|s)
        gamma: Discount factor
        theta: Convergence threshold

    Returns:
        Dict mapping (s, a) -> Q-value rounded to 4 decimal places
    """
    Q = {(s, a): 0.0 for s in states for a in actions}

    while True:
        new_Q = {}
        delta = 0.0

        for s in states:
            for a in actions:
                q = 0.0

                for next_s in states:
                    p = transition_probs.get((s, a, next_s), 0)
                    r = rewards.get((s, a, next_s), 0)

                    expected_q = sum(
                        policy.get((next_s, next_a), 0) * Q[(next_s, next_a)]
                        for next_a in actions
                    )

                    q += p * (r + gamma * expected_q)

                new_Q[(s, a)] = q
                delta = max(delta, abs(q - Q[(s, a)]))

        Q = new_Q

        if delta < theta:
            break

    return {key: round(value, 4) for key, value in Q.items()}

if __name__ == "__main__":
    result = bellman_q_value([0], [0], {(0,0,0): 1.0}, {(0,0,0): 5.0}, {(0,0): 1.0}, 0.5)
    print(result[(0, 0)]) # Expected output: 10.0