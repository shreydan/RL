import random
from pathlib import Path
from dataclasses import dataclass, field
from collections import Counter
from typing import List

@dataclass
class Guess:
    word: str
    guessed: bool = False

    green_reward = 1.0
    yellow_reward = 0.5
    gray_reward = 0.

    def reset(self):
        self.green: List[int] = list()
        self.yellow: List[int] = list()
        self.gray: List[int] = list()

    def reward(self, guess: str) -> float:

        self.reset()

        self.guess = guess
        if len(guess) != 5:
            return -1.0
        
        reward = 0.

        remaining = Counter(self.word)

        for i in range(5):
            if guess[i] == self.word[i]:
                self.green.append(i)
                reward += self.green_reward
                remaining[guess[i]] -= 1

        for i in range(5):
            if i in self.green:
                continue

            g = guess[i]

            if remaining[g] > 0:
                self.yellow.append(i)
                reward += self.yellow_reward
                remaining[g] -= 1
            else:
                self.gray.append(i)
                reward += self.gray_reward

        if self.word == guess:
            self.guessed = True
            reward = 7.0

        return reward
    
    @property
    def text_output(self):
        if not hasattr(self, 'guess'):
            return ""
        output = f"{self.guess}\n"
        for idx in range(5):
            c = self.guess[idx]
            if idx in self.green:
                _type = 'correct'
            elif idx in self.yellow:
                _type = 'in word, but wrong position'
            elif idx in self.gray:
                _type = 'incorrect'

            output += f"[ {c} ] : {_type}\n"
        output += f"\nGUESSED: {'YES!' if self.guessed else 'NO!'}\n\n"
        return output


class Wordle:
    def __init__(self, mode='text'):
        self.mode = mode
        __file__ = './text.txt'
        words_path = Path(__file__).parent / 'words.txt'
        with open(words_path) as f:
            self.words = [x.strip() for x in f.readlines()]
        
    def reset(self):
        self.word = random.choice(self.words)
        self.guess_list = list()
        self.chances_left = 6
        self.rewards = list()

    @property
    def history(self):
        if len(self.guess_list) == 0:
            return None
        text = "Your previous guesses are as follows:\n"
        for g in self.guess_list:
            text += g.text_output
        
        return text

    def step(self, action: str):
        guesser = Guess(self.word)
        action = action.strip().lower()
        
        if action not in self.words:
            return -1.0, f"not a valid word\nenter your next guess:", self.chances_left == 0, None 
        
        reward = guesser.reward(action)
        self.chances_left -= 1
        chance_penalty = -0.1 * (6 - self.chances_left)
        reward += chance_penalty
        terminated = guesser.guessed or self.chances_left == 0
        self.guess_list.append(guesser)

        observation = f"\nyou have {self.chances_left} guesses remaining\nenter your next guess:\n" if not terminated else None
        
        return reward, observation, terminated, self.history
