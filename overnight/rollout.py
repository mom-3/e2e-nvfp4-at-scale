"""Fixed-shape chess GRPO rollouts with constrained legal committed moves."""

import collections
import dataclasses

import chess
import numpy as np
import torch

from .prepare import VOCAB, move_ids


THINK = VOCAB["<T>"]
END_THINK = VOCAB["</T>"]
CALL = VOCAB["<call_env>"]
EOS = VOCAB["<eos>"]


@dataclasses.dataclass
class Episode:
    puzzle: dict
    seed: int

    def __post_init__(self):
        self.board = chess.Board(self.puzzle["fen"])
        self.tokens = list(self.puzzle["prompt"])
        self.decisions = []
        self.turn = 0
        self.won = False
        self.phase = "think"
        self.thought = 0
        self.candidates = {}
        self.prefix = ()
        self.rng = np.random.default_rng(self.seed)
        self.tokens.append(THINK)

    def allowed(self):
        if self.phase == "think":
            return list(range(3, 79)) + [VOCAB["<sep>"], END_THINK]
        if self.phase == "move":
            return sorted({ids[len(self.prefix)] for ids in self.candidates if ids[:len(self.prefix)] == self.prefix})
        return []

    def begin_move(self):
        self.phase = "move"
        self.prefix = ()
        # Include the delimiter so shorter legal encodings are never ambiguous.
        self.candidates = {tuple(move_ids(self.board, m) + [CALL]): m for m in self.board.legal_moves}
        if not self.candidates:
            self.phase = "done"

    def sample(self, logits, support, thought_limit):
        allowed_logits = logits[support].astype(np.float64)
        weights = np.exp(allowed_logits - allowed_logits.max())
        probs = weights / weights.sum()
        choice = self.rng.choice(len(support), p=probs)
        token = support[choice]
        if len(support) > 1:
            self.decisions.append((len(self.tokens) - 1, support, np.float32(np.log(probs[choice]))))
        self.tokens.append(token)
        if self.phase == "think":
            self.thought += 1
            if token == END_THINK or self.thought == thought_limit:
                if token != END_THINK:
                    self.tokens.append(END_THINK)
                self.begin_move()
        elif self.phase == "move":
            self.prefix += (token,)
            if token == CALL:
                self.commit()

    def commit(self):
        move = self.candidates[self.prefix]
        line = self.puzzle["line"]
        if move.uci() != line[self.turn]:
            self.phase = "done"
            self.tokens.append(EOS)
            return
        self.board.push(move)
        self.turn += 1
        if self.turn == len(line):
            self.won = True
            self.phase = "done"
            self.tokens.append(EOS)
            return
        reply = self.board.parse_uci(line[self.turn])
        self.tokens.extend(move_ids(self.board, reply))
        self.board.push(reply)
        self.turn += 1
        self.tokens.append(THINK)
        self.phase = "think"
        self.thought = 0


def rollout(model, batch, seeds, device, width, thought_limit=12):
    episodes = [Episode(item, seed) for item, seed in zip(batch, seeds, strict=True)]
    tensor = np.zeros((len(episodes), width), dtype=np.int64)
    with torch.no_grad():
        while True:
            support = []
            for episode in episodes:
                if len(episode.tokens) + 10 >= width:
                    episode.phase = "done"
                allowed = episode.allowed()
                # Forced tokens do not need a model forward or a policy loss.
                while len(allowed) == 1:
                    episode.sample(np.zeros(len(VOCAB)), allowed, thought_limit)
                    if len(episode.tokens) + 10 >= width:
                        episode.phase = "done"
                    allowed = episode.allowed()
                support.append(allowed)
            if not any(support):
                break
            for index, episode in enumerate(episodes):
                tensor[index, :len(episode.tokens)] = episode.tokens
            position = np.array([len(e.tokens) - 1 for e in episodes])
            tokens = device.tensor(tensor)
            positions = device.tensor(position)
            output = model(tokens, at=positions).detach().cpu().numpy()
            for episode, logits, allowed in zip(episodes, output, support, strict=True):
                if allowed:
                    episode.sample(logits, allowed, thought_limit)
    action_mask = np.zeros((len(episodes), width - 1), dtype=np.bool_)
    allowed_tokens = np.ones((len(episodes), width - 1, len(VOCAB)), dtype=np.bool_)
    behavior = np.zeros((len(episodes), width - 1), dtype=np.float32)
    for index, episode in enumerate(episodes):
        tensor[index, :len(episode.tokens)] = episode.tokens
        for position, allowed, logp in episode.decisions:
            allowed_tokens[index, position, :] = False
            allowed_tokens[index, position, allowed] = True
            action_mask[index, position] = True
            behavior[index, position] = logp
    scores = np.array([e.won for e in episodes], dtype=np.float32)
    metrics = collections.Counter({"solved": int(scores.sum()), "episodes": len(episodes)})
    metrics["decisions"] = int(action_mask.sum())
    return tuple(map(device.tensor, (tensor, action_mask, allowed_tokens, behavior))), scores, metrics


def log_probs(model, tokens, allowed):
    logits = model(tokens)[:, :-1].float().masked_fill(~allowed, -1e9)
    return logits.log_softmax(dim=-1).gather(-1, tokens[:, 1:, None]).squeeze(-1)
