import random
import time

class Nim():

    def __init__(self, initial=[1, 3, 5, 7]):
        """
        Initialize game board with piles.
        """
        self.piles = initial.copy()
        self.player = 0

    @classmethod
    def available_actions(cls, piles):
        """
        Nim.available_actions(piles) takes a `piles` list as input
        and returns all of the available actions `(i, n)` in that state.
        """
        actions = set()
        for i, pile in enumerate(piles):
            for n in range(1, pile + 1):
                actions.add((i, n))
        return actions

    @classmethod
    def other_player(cls, player):
        """
        Nim.other_player(player) returns the player that is not
        `player`. `player` must be 0 or 1.
        """
        return 1 - player

    def switch_player(self):
        """
        Switch the current player to the other player.
        """
        self.player = Nim.other_player(self.player)

    def move(self, action):
        """
        Make the move `action` for the current player.
        `action` must be a tuple `(i, n)`.
        """
        pile, n = action

        # Check for errors
        if pile < 0 or pile >= len(self.piles):
            raise Exception("Invalid pile")
        if n < 1 or n > self.piles[pile]:
            raise Exception("Invalid number of objects")

        # Update pile
        self.piles[pile] -= n
        self.switch_player()

class NimAI():

    def __init__(self, alpha=0.5, epsilon=0.1):
        """
        Initialize AI with an empty Q-learning dictionary,
        an alpha (learning rate), and an epsilon (exploration rate).
        """
        self.q = dict()
        self.alpha = alpha
        self.epsilon = epsilon

    def update(self, old_state, action, new_state, reward):
        """
        Update Q-learning model, given an old state, an action taken,
        a new state, and the reward received from that action.
        """
        old = self.get_q_value(old_state, action)
        best_future = self.best_future_reward(new_state)
        self.update_q_value(old_state, action, old, reward, best_future)

    def get_q_value(self, state, action):
        """
        Return the Q-value for the state and action.
        If no Q-value exists yet in self.q, return 0.
        """
        state_tuple = tuple(state)
        if (state_tuple, action) in self.q:
            return self.q[(state_tuple, action)]
        return 0

    def update_q_value(self, state, action, old_q, reward, future_rewards):
        """
        Update the Q-value for the state and action given the old Q-value,
        the current reward, and the estimated future rewards.
        """
        state_tuple = tuple(state)
        self.q[(state_tuple, action)] = old_q + self.alpha * (reward + future_rewards - old_q)

    def best_future_reward(self, state):
        """
        Given a state, return the best possible future Q-value for any available action.
        Returns 0 if no actions are available.
        """
        actions = Nim.available_actions(state)
        if not actions:
            return 0

        best_val = float("-inf")
        for action in actions:
            val = self.get_q_value(state, action)
            if val > best_val:
                best_val = val
        return best_val

    def choose_action(self, state, epsilon=True):
        """
        Given a state, return an action to take.
        If epsilon is True, explore with probability self.epsilon.
        Otherwise, choose the best action based on Q-values.
        """
        actions = list(Nim.available_actions(state))

        # Epsilon-Greedy Exploration Strategy
        if epsilon and random.random() < self.epsilon:
            return random.choice(actions)

        # Exploitation: Choose the action with the highest Q-value
        best_action = None
        best_val = float("-inf")
        for action in actions:
            val = self.get_q_value(state, action)
            if val > best_val:
                best_val = val
                best_action = action

        return best_action

def train(n):
    """
    Train an AI by playing n games against itself.
    """
    player = NimAI()

    # Play n games
    for i in range(n):
        if (i + 1) % 1000 == 0:
            print(f"Playing training game {i + 1}")
        game = Nim()

        # Keep track of last move made by either player
        last = {
            0: {"state": None, "action": None},
            1: {"state": None, "action": None}
        }

        # Game loop
        while True:

            # Keep track of current state and action
            state = game.piles.copy()
            action = player.choose_action(game.piles)

            # Keep track of last state and action for this player
            last[game.player]["state"] = state
            last[game.player]["action"] = action

            # Make move
            game.move(action)
            new_state = game.piles.copy()

            # When game is over, update Q-values with rewards
            if game.piles == [0, 0, 0, 0]:

                # Current player lost (the one who took the last object)
                player.update(
                    last[game.player]["state"],
                    last[game.player]["action"],
                    new_state,
                    -1
                )

                # The other player won
                player.update(
                    last[Nim.other_player(game.player)]["state"],
                    last[Nim.other_player(game.player)]["action"],
                    new_state,
                    1
                )
                break

            # If game is not over, update the other player's Q-value based on the future state
            elif last[game.player]["state"] is not None:
                player.update(
                    last[game.player]["state"],
                    last[game.player]["action"],
                    new_state,
                    0
                )

    print("Done training")

    # Return the trained AI
    return player

def play(ai):
    """
    Play human game against the AI.
    """
    game = Nim()

    # Game loop
    while True:

        # Print current state of piles
        print()
        print("Piles:")
        for i, pile in enumerate(game.piles):
            print(f"Pile {i}: {pile}")
        print()

        # Get available actions
        available_actions = Nim.available_actions(game.piles)
        time.sleep(1)

        # AI's turn
        if game.player == 0:
            print("AI's Turn")
            action = ai.choose_action(game.piles, epsilon=False)
            print(f"AI chose to take {action[1]} from pile {action[0]}.")

        # Human's turn
        else:
            print("Your Turn")
            while True:
                try:
                    pile = int(input("Choose Pile: "))
                    n = int(input("Choose Amount: "))
                    if (pile, n) in available_actions:
                        action = (pile, n)
                        break
                except ValueError:
                    pass
                print("Invalid move, try again.")

        # Make move
        game.move(action)

        # Check for winner
        if game.piles == [0, 0, 0, 0]:
            print()
            print("GAME OVER")
            winner = "Human" if game.player == 0 else "AI"
            print(f"Winner is {winner}!")
            return
