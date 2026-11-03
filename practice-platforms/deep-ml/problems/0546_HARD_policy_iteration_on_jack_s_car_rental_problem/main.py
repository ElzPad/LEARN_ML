import math
import numpy as np

def jacks_car_rental(max_cars, max_move, rental_credit, move_cost,
                     request_lambda, return_lambda, gamma,
                     poisson_upper_bound=11, theta=0.01):
    """
    Solve a simplified car rental MDP using policy iteration.
    
    Args:
        max_cars: int, maximum cars at each location
        max_move: int, maximum cars moved per night
        rental_credit: float, revenue per rental
        move_cost: float, cost per car moved
        request_lambda: tuple (lambda1, lambda2) for Poisson request rates
        return_lambda: tuple (lambda1, lambda2) for Poisson return rates
        gamma: float, discount factor
        poisson_upper_bound: int, Poisson truncation (default 11)
        theta: float, policy evaluation convergence threshold (default 0.01)
    
    Returns:
        tuple: (policy, value, num_iterations)
            policy: list of lists of int, optimal cars to move from loc1 to loc2
            value: list of lists of float, rounded to 2 decimals
            num_iterations: int, number of policy improvement steps
    """
    size = max_cars + 1
    policy = np.zeros((size, size), dtype=int)
    V = np.zeros((size, size))

    def poisson_probs(lam):
        return [math.exp(-lam) * lam**k / math.factorial(k)
                for k in range(poisson_upper_bound)]

    # Each location depends only on its own cars, requests and returns.
    transitions = []
    rewards = []
    for request_rate, return_rate in zip(request_lambda, return_lambda):
        request_probs = poisson_probs(request_rate)
        return_probs = poisson_probs(return_rate)
        P = np.zeros((size, size))
        R = np.zeros(size)
        for cars in range(size):
            for requests, request_prob in enumerate(request_probs):
                rentals = min(cars, requests)
                for returns, return_prob in enumerate(return_probs):
                    prob = request_prob * return_prob
                    next_cars = min(cars - rentals + returns, max_cars)
                    P[cars, next_cars] += prob
                    R[cars] += prob * rental_credit * rentals
        transitions.append(P)
        rewards.append(R)

    P1, P2 = transitions
    R1, R2 = rewards
    # Raw truncated probabilities have total mass below one. Each location's
    # reward must also be weighted by the other location's probability mass.
    rental_rewards = R1[:, None] * P2.sum(axis=1)[None, :] + R2[None, :] * P1.sum(axis=1)[:, None]

    def expected_return(i, j, action):
        cars1, cars2 = i - action, j + action
        future_value = P1[cars1] @ V @ P2[cars2]
        return (-move_cost * abs(action) + rental_rewards[cars1, cars2]
                + gamma * future_value)

    num_iterations = 0
    while True:
        # Evaluation: convergence loop from 0142, in-place updates from 0545.
        while True:
            delta = 0.0
            for i in range(size):
                for j in range(size):
                    old_value = V[i, j]
                    V[i, j] = expected_return(i, j, policy[i, j])
                    delta = max(delta, abs(V[i, j] - old_value))
            if delta < theta:
                break

        # Improvement: greedy action selection as in 0511.
        stable = True
        num_iterations += 1
        for i in range(size):
            for j in range(size):
                old_action = policy[i, j]
                best_value = -math.inf
                # Ascending actions and strict > preserve the smallest tie.
                for action in range(-max_move, max_move + 1):
                    if not (0 <= i - action <= max_cars
                            and 0 <= j + action <= max_cars):
                        continue
                    value = expected_return(i, j, action)
                    if value > best_value:
                        best_value = value
                        policy[i, j] = action
                if policy[i, j] != old_action:
                    stable = False
        if stable:
            return policy.tolist(), np.round(V, 2).tolist(), num_iterations

if __name__ == "__main__":
    result = jacks_car_rental(2, 1, 10, 2, (1, 2), (1, 1), 0.0,
                              poisson_upper_bound=7)
    print(result) # Expected: ([[0, 0, 0], [1, 0, 0], [1, 1, 0]],
    #                         [[0.0, 8.6, 14.49], [6.6, 14.89, 20.78],
    #                         [12.89, 18.78, 23.41]], 2)
