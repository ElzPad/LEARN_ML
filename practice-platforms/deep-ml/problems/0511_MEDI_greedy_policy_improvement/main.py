def greedy_policy_improvement(V: dict, transitions: dict, gamma: float) -> tuple:
    """
    Perform greedy policy improvement given a value function and MDP model.
    
    Args:
        V: dict mapping state -> float (state-value function)
        transitions: dict mapping (state, action) -> list of (probability, next_state, reward)
        gamma: float, discount factor
    
    Returns:
        tuple: (policy, Q)
            policy: dict mapping state -> best action
            Q: dict mapping (state, action) -> float
    """
    states = V.keys()
    
    Q, policy = {}, {}

    for s in states:
        actions = [a for (state, a) in transitions if state == s]
        for a in actions:
            Q[(s,a)] = 0
            for t in transitions[(s,a)]:
                Q[(s,a)] += t[0] * (t[2] + gamma * V[t[1]])

            if (s not in policy
            or Q[(s,a)] > Q[(s,policy[s])]
            or (Q[(s,a)] == Q[(s,policy[s])] and a < policy[s])):
                policy[s] = a

    return policy, Q

if __name__ == "__main__":
    V = {'A': 1.0, 'B': 2.0, 'terminal': 0.0}
    transitions = {
        ('A', 'left'): [(1.0, 'B', 1.0)],
        ('A', 'right'): [(1.0, 'terminal', 5.0)],
        ('B', 'left'): [(1.0, 'A', 0.0)],
        ('B', 'right'): [(1.0, 'terminal', 3.0)]
    }
    gamma = 0.9
    policy, Q = greedy_policy_improvement(V, transitions, gamma)
    for s in sorted(policy):
        print(f"{s}: {policy[s]}")
    for k in sorted(Q):
        print(f"Q{k} = {round(Q[k], 4)}")

    # Expected output:
    '''
    A: right
    B: right
    Q('A', 'left') = 2.8
    Q('A', 'right') = 5.0
    Q('B', 'left') = 0.9
    Q('B', 'right') = 3.0
    '''