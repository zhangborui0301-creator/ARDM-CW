# mdpAgents.py
# parsons/20-nov-2017
#
# Version 1
#
# The starting point for CW2.
#
# Intended to work with the PacMan AI projects from:
#
# http://ai.berkeley.edu/
#
# These use a simple API that allow us to control Pacman's interaction with
# the environment adding a layer on top of the AI Berkeley code.
#
# As required by the licensing agreement for the PacMan AI we have:
#
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).

# The agent here is was written by Simon Parsons, based on the code in
# pacmanAgents.py

from collections import defaultdict, deque

from pacman import Directions
from game import Agent
import api


class MDPAgent(Agent):
    """Pacman controller that solves the environment as an MDP."""

    def __init__(self):
        super().__init__()
        # Parameters of the MDP.
        self.discount = 0.9
        self.living_reward = -0.1
        self.food_reward = 10.0
        self.capsule_reward = 25.0
        self.ghost_penalty = -500.0
        self.ghost_prediction_depth = 3
        self.ghost_prediction_penalties = {
            0: self.ghost_penalty,
            1: -400.0,
            2: -200.0,
            3: -75.0,
        }
        self.scared_reward = 150.0
        self.max_iterations = 80
        self.convergence_tolerance = 1e-3
        self.food_distance_weight = 4.0
        self.win_reward = 500.0

        # Layout data that we fill in during registerInitialState.
        self.walls = set()
        self.states = []
        self.legal_moves = {}
        self.transition_model = {}
        self.current_values = {}

        # Useful constants for handling movement.
        self.action_vectors = {
            Directions.NORTH: (0, 1),
            Directions.SOUTH: (0, -1),
            Directions.EAST: (1, 0),
            Directions.WEST: (-1, 0),
            Directions.STOP: (0, 0),
        }
        self.perpendicular = {
            Directions.NORTH: (Directions.WEST, Directions.EAST),
            Directions.SOUTH: (Directions.EAST, Directions.WEST),
            Directions.EAST: (Directions.NORTH, Directions.SOUTH),
            Directions.WEST: (Directions.SOUTH, Directions.NORTH),
        }

        # Motion model parameters that match api.makeMove().
        self.forward_prob = getattr(api, "directionProb", 0.8)
        self.side_prob = 0.5 * (1.0 - self.forward_prob)

    # Gets run after an MDPAgent object is created and once there is
    # game state to access.
    def registerInitialState(self, state):
        self._initialize_layout(state)

    # This is what gets run in between multiple games
    def final(self, state):
        # Reset value estimates so each game starts fresh.
        self.current_values = {position: 0.0 for position in self.states}

    def getAction(self, state):
        # Solve the MDP for the current percepts and return the greedy action.
        position = api.whereAmI(state)
        legal = api.legalActions(state)

        rewards = self._build_reward_map(state)
        self.current_values = self._value_iteration(rewards)

        best_action = self._select_best_action(position, legal, self.current_values, rewards)
        if best_action is None:
            # No legal move, so remain in place.
            best_action = Directions.STOP

        return api.makeMove(best_action, legal)

    # ------------------------------------------------------------------
    # Layout helpers
    # ------------------------------------------------------------------
    def _initialize_layout(self, state):
        """Cache wall positions, legal moves and transition probabilities."""
        self.walls = set(api.walls(state))
        # Determine the extent of the world from the wall coordinates.
        width = max(x for x, _ in self.walls) + 1
        height = max(y for _, y in self.walls) + 1

        self.states = [
            (x, y)
            for x in range(width)
            for y in range(height)
            if (x, y) not in self.walls
        ]

        self.legal_moves = {position: self._compute_legal_moves(position) for position in self.states}
        self.transition_model = self._build_transition_model()
        self.current_values = {position: 0.0 for position in self.states}

    def _compute_legal_moves(self, position):
        """Return the set of legal primitive actions from the given position."""
        legal = []
        legal = [Directions.STOP]
        for direction, vector in self.action_vectors.items():
            if direction == Directions.STOP:
                continue
            new_pos = (position[0] + vector[0], position[1] + vector[1])
            if new_pos not in self.walls:
                legal.append(direction)
        return legal

    def _build_transition_model(self):
        """Pre-compute transition probabilities for every state and action."""
        transitions = {}
        for position in self.states:
            transitions[position] = {}
            for action in self.legal_moves[position]:
                distribution = defaultdict(float)
                if action == Directions.STOP:
                    distribution[position] = 1.0
                else:
                    self._accumulate_transition(distribution, position, action, self.forward_prob)
                    for perp in self.perpendicular[action]:
                        self._accumulate_transition(distribution, position, perp, self.side_prob)
                transitions[position][action] = list(distribution.items())
        return transitions

    def _accumulate_transition(self, distribution, position, direction, probability):
        """Add probability mass for moving in a certain direction."""
        if probability <= 0:
            return
        target = self._next_position(position, direction)
        distribution[target] += probability

    def _next_position(self, position, direction):
        if direction not in self.action_vectors:
            return position
        if direction not in self.legal_moves[position]:
            return position
        dx, dy = self.action_vectors[direction]
        return position[0] + dx, position[1] + dy

    # ------------------------------------------------------------------
    # Reward model
    # ------------------------------------------------------------------
    def _build_reward_map(self, state):
        """Create a reward value for each state based on the current percepts."""
        rewards = {position: self.living_reward for position in self.states}

        # Reward food and capsules.
        foods = set(api.food(state))
        for food in foods:
            if food in rewards:
                rewards[food] += self.food_reward

        for capsule in api.capsules(state):
            if capsule in rewards:
                rewards[capsule] += self.capsule_reward

        # If we already cleared the map, incentivise the final move, otherwise
        # guide Pacman towards the remaining food.
        if not foods:
            for position in rewards:
                rewards[position] += self.win_reward
        else:
            distance_bonus = self._food_distance_bonus(foods)
            for position, bonus in distance_bonus.items():
                rewards[position] += bonus

        # Penalise or encourage ghosts depending on whether they are scared.
        for ghost_position, scared in api.ghostStates(state):
            if ghost_position not in rewards:
                continue
            if scared:
                rewards[ghost_position] = max(rewards[ghost_position], self.scared_reward)
            else:
                influence = self._ghost_reachable_positions(ghost_position)
                for location, steps in influence.items():
                    penalty = self.ghost_prediction_penalties.get(
                        min(steps, self.ghost_prediction_depth),
                        self.ghost_prediction_penalties[self.ghost_prediction_depth],
                    )
                    rewards[location] = min(rewards[location], penalty)

        return rewards

    def _food_distance_bonus(self, foods):
        """Return a dense reward encouraging Pacman to move toward food."""
        bonus = {position: 0.0 for position in self.states}
        if not foods:
            return bonus

        distances = {position: float("inf") for position in self.states}
        queue = deque()
        for food in foods:
            if food in distances:
                distances[food] = 0
                queue.append(food)

        while queue:
            current = queue.popleft()
            current_distance = distances[current]
            for action in self.legal_moves[current]:
                if action == Directions.STOP:
                    continue
                successor = self._next_position(current, action)
                if distances[successor] > current_distance + 1:
                    distances[successor] = current_distance + 1
                    queue.append(successor)

        for position, distance in distances.items():
            if distance == float("inf"):
                continue
            bonus[position] += self.food_distance_weight / (1.0 + distance)

        return bonus

    def _ghost_reachable_positions(self, start):
        """Return squares a ghost can reach within the prediction depth."""
        reachable = {start: 0}
        frontier = deque([start])
        while frontier:
            current = frontier.popleft()
            current_steps = reachable[current]
            if current_steps >= self.ghost_prediction_depth:
                continue
            for action in self.legal_moves.get(current, []):
                if action == Directions.STOP:
                    continue
                successor = self._next_position(current, action)
                if successor not in reachable or reachable[successor] > current_steps + 1:
                    reachable[successor] = current_steps + 1
                    frontier.append(successor)
        return reachable

    # ------------------------------------------------------------------
    # Value Iteration
    # ------------------------------------------------------------------
    def _value_iteration(self, rewards):
        values = self.current_values.copy()
        for _ in range(self.max_iterations):
            delta = 0
            new_values = {}
            for position in self.states:
                actions = self.transition_model[position]
                if not actions:
                    new_values[position] = rewards[position]
                    continue
                best_q = max(self._q_value(position, action, values) for action in actions)
                updated = rewards[position] + self.discount * best_q
                new_values[position] = updated
                delta = max(delta, abs(updated - values[position]))
            values = new_values
            if delta < self.convergence_tolerance:
                break
        return values

    def _q_value(self, position, action, values):
        q = 0.0
        for successor, probability in self.transition_model[position][action]:
            q += probability * values[successor]
        return q

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------
    def _select_best_action(self, position, legal_actions, values, rewards):
        best_action = None
        best_value = float("-inf")
        prioritized = [action for action in legal_actions if action != Directions.STOP]
        if not prioritized:
            prioritized = list(legal_actions)

        for action in prioritized:
            if action not in self.transition_model[position]:
                continue
            future = self._q_value(position, action, values)
            q_value = rewards[position] + self.discount * future
            if q_value > best_value:
                best_value = q_value
                best_action = action
        return best_action
