"""Playable games against FRIDAY's deterministic AI (no LLM tokens required).

Every game is a small state machine with ``move(raw)`` and ``render()``. The
TUI exposes them through ``/games``, ``/game <id> [move]``, ``/move <move>``
and ``/resign``. All games run locally and are fully testable with a seed.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable

BOARD_COLS = "abcdefgh"


class GameError(ValueError):
    """Invalid move or game usage error."""


@dataclass(frozen=True)
class GameInfo:
    id: str
    name: str
    aliases: tuple[str, ...]
    blurb: str
    moves: str


GAME_INFOS: tuple[GameInfo, ...] = (
    GameInfo("tic-tac-toe", "Tic-Tac-Toe", ("tic", "ttt", "xo"), "3x3 against a perfect minimax AI", "cell 1-9"),
    GameInfo("connect-four", "Connect Four", ("connect4", "c4", "four"), "6x7 gravity board, AI looks ahead", "column 1-7"),
    GameInfo("reversi", "Reversi / Othello", ("othello", "rev"), "8x8 flip discs, AI prefers corners", "square like d3"),
    GameInfo("nim", "Nim", ("heaps",), "3 heaps, remove any number from one heap; AI uses XOR", "<heap> <count>, e.g. 1 2"),
    GameInfo("21", "Take 21", ("take21", "twentyone", "count21"), "Take 1-3 from 21; whoever takes the last wins", "1, 2 or 3"),
    GameInfo("rock-paper-scissors", "Rock Paper Scissors", ("rps", "rockpaper"), "Best of 5; AI predicts your next move", "rock | paper | scissors"),
    GameInfo("mastermind", "Mastermind", ("code", "puzzle"), "Crack the AI's 4-peg colour code in 10 tries", "4 letters A-F, e.g. ABCD"),
    GameInfo("hangman", "Hangman", ("hang",), "Guess the AI's secret word before 6 misses", "a letter or the whole word"),
    GameInfo("wordle", "Wordle", ("word",), "Guess the AI's 5-letter word in 6 tries", "5-letter word"),
    GameInfo("number-guess", "Number Guess", ("number", "guess"), "AI picks 1-100; find it in 8 guesses", "number 1-100"),
    GameInfo("word-scramble", "Word Scramble", ("scramble", "anagram"), "Unscramble the AI's word in 4 tries", "your guess"),
    GameInfo("dice-duel", "Dice Duel (Pig)", ("pig", "dice"), "Race the AI to 100 points; roll or hold", "roll | hold"),
    GameInfo("blackjack", "Blackjack", ("bj", "cards"), "Beat the AI dealer without busting", "hit | stand"),
    GameInfo("math", "Math Duel", ("math-duel", "quiz"), "5 quick arithmetic rounds vs the AI", "the answer as a number"),
)

GAME_INDEX: dict[str, GameInfo] = {}
for _info in GAME_INFOS:
    for _key in (_info.id, *_info.aliases):
        GAME_INDEX[_key.lower()] = _info


def resolve_game_id(raw: str) -> GameInfo | None:
    key = re.sub(r"[\s_]+", "-", (raw or "").strip().lower())
    return GAME_INDEX.get(key)


def _result_phrase(winner: str) -> str:
    if winner == "you":
        return "You win!"
    if winner == "ai":
        return "AI wins!"
    if winner == "draw":
        return "Draw!"
    return "In progress"


class BaseGame:
    id = "game"
    methods: Callable[[str], str] | None = None

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random()
        self.done = False
        self.winner = ""

    def _finish(self, winner: str, message: str = "") -> str:
        self.done = True
        self.winner = winner
        suffix = f" {message}" if message else ""
        return f"{_result_phrase(winner)}{suffix}"

    def move(self, raw: str) -> str:  # pragma: no cover - overridden
        raise NotImplementedError

    def render(self) -> str:  # pragma: no cover - overridden
        raise NotImplementedError

    def status(self) -> str:
        return _result_phrase(self.winner)


# ---------------------------------------------------------------- tic-tac-toe
TTT_LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


class TicTacToe(BaseGame):
    id = "tic-tac-toe"

    def __init__(self, rng=None):
        super().__init__(rng)
        self.board = [" "] * 9

    def _winner(self, b: list[str]) -> str:
        for a, c, d in TTT_LINES:
            if b[a] != " " and b[a] == b[c] == b[d]:
                return b[a]
        return "draw" if " " not in b else ""

    @staticmethod
    def _open(b: list[str]) -> list[int]:
        return [i for i, c in enumerate(b) if c == " "]

    def _minimax(self, b: list[str], turn: str) -> tuple[int, int]:
        w = self._winner(b)
        if w == "O":
            return 10, -1
        if w == "X":
            return -10, -1
        if w == "draw":
            return 0, -1
        best_score = -99 if turn == "O" else 99
        best_move = -1
        for i in self._open(b):
            b[i] = turn
            score, _ = self._minimax(b, "X" if turn == "O" else "O")
            b[i] = " "
            if turn == "O":
                if score > best_score:
                    best_score, best_move = score, i
            else:
                if score < best_score:
                    best_score, best_move = score, i
        return best_score, best_move

    def move(self, raw: str) -> str:
        text = raw.strip()
        if not re.fullmatch(r"[1-9]", text):
            raise GameError("tic-tac-toe moves are cells 1-9.")
        idx = int(text) - 1
        if self.board[idx] != " ":
            raise GameError(f"Cell {text} is already taken.")
        self.board[idx] = "X"
        w = self._winner(self.board)
        if w == "X":
            return self._finish("you")
        if w == "draw":
            return self._finish("draw")
        _, ai = self._minimax(self.board, "O")
        self.board[ai] = "O"
        w = self._winner(self.board)
        if w == "O":
            return self._finish("ai", f"(AI played {ai + 1})")
        if w == "draw":
            return self._finish("draw", f"(AI played {ai + 1})")
        return f"You played {text}; AI played {ai + 1}."

    def render(self) -> str:
        cells = [c if c != " " else str(i + 1) for i, c in enumerate(self.board)]
        rows = [" {} │ {} │ {}".format(*cells[i : i + 3]) for i in (0, 3, 6)]
        return "\n───┼───┼───\n".join(rows) + f"\n{self.status()}" + ("" if self.done else " · legal: " + " ".join(str(i + 1) for i in self._open(self.board)))


# ------------------------------------------------------------------ connect 4
class ConnectFour(BaseGame):
    id = "connect-four"
    ROWS, COLS = 6, 7

    def __init__(self, rng=None):
        super().__init__(rng)
        self.board = [["." for _ in range(7)] for _ in range(6)]

    def _drop_row(self, b, col: int) -> int:
        for row in range(5, -1, -1):
            if b[row][col] == ".":
                return row
        return -1

    def _win(self, b, mark: str) -> bool:
        for r in range(6):
            for c in range(7):
                if b[r][c] != mark:
                    continue
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    cells = []
                    for k in range(4):
                        rr, cc = r + dr * k, c + dc * k
                        if 0 <= rr < 6 and 0 <= cc < 7 and b[rr][cc] == mark:
                            cells.append((rr, cc))
                        else:
                            break
                    if len(cells) == 4:
                        return True
        return False

    def _full(self, b) -> bool:
        return all(b[0][c] != "." for c in range(7))

    def _legal(self, b) -> list[int]:
        return [c for c in range(7) if b[0][c] == "."]

    def _score_window(self, cells: list[str], mark: str) -> int:
        opp = "O" if mark == "X" else "X"
        mine = cells.count(mark)
        theirs = cells.count(opp)
        empty = cells.count(".")
        if mine and theirs:
            return 0
        if mine == 4:
            return 100000
        if mine == 3 and empty == 1:
            return 60
        if mine == 2 and empty == 2:
            return 8
        if theirs == 3 and empty == 1:
            return -80
        if theirs == 2 and empty == 2:
            return -8
        return 0

    def _evaluate(self, b) -> int:
        score = 0
        # centre preference
        for r in range(6):
            if b[r][3] == "O":
                score += 6
            elif b[r][3] == "X":
                score -= 6
        windows = []
        for r in range(6):
            for c in range(4):
                windows.append([b[r][c + k] for k in range(4)])
        for c in range(7):
            for r in range(3):
                windows.append([b[r + k][c] for k in range(4)])
        for r in range(3):
            for c in range(4):
                windows.append([b[r + k][c + k] for k in range(4)])
                windows.append([b[r + 3 - k][c + k] for k in range(4)])
        for w in windows:
            score += self._score_window(w, "O")
            score -= self._score_window(w, "X") // 2
        return score

    def _minimax(self, b, depth: int, maximizing: bool, alpha: int, beta: int) -> int:
        if self._win(b, "O"):
            return 100000 + depth
        if self._win(b, "X"):
            return -100000 - depth
        if depth == 0 or self._full(b):
            return self._evaluate(b)
        cols = sorted(self._legal(b), key=lambda c: abs(c - 3))
        if maximizing:
            best = -10**9
            for c in cols:
                r = self._drop_row(b, c)
                b[r][c] = "O"
                best = max(best, self._minimax(b, depth - 1, False, alpha, beta))
                b[r][c] = "."
                alpha = max(alpha, best)
                if beta <= alpha:
                    break
            return best
        best = 10**9
        for c in cols:
            r = self._drop_row(b, c)
            b[r][c] = "X"
            best = min(best, self._minimax(b, depth - 1, True, alpha, beta))
            b[r][c] = "."
            beta = min(beta, best)
            if beta <= alpha:
                break
        return best

    def _ai_move(self) -> int:
        cols = sorted(self._legal(self.board), key=lambda c: abs(c - 3))
        best_col = cols[0]
        best_val = -10**9
        for c in cols:
            r = self._drop_row(self.board, c)
            self.board[r][c] = "O"
            val = self._minimax(self.board, 3, False, -10**9, 10**9)
            self.board[r][c] = "."
            if val > best_val:
                best_val, best_col = val, c
        return best_col

    def move(self, raw: str) -> str:
        text = raw.strip()
        if not re.fullmatch(r"[1-7]", text):
            raise GameError("connect-four moves are columns 1-7.")
        col = int(text) - 1
        row = self._drop_row(self.board, col)
        if row < 0:
            raise GameError(f"Column {text} is full.")
        self.board[row][col] = "X"
        if self._win(self.board, "X"):
            return self._finish("you")
        if self._full(self.board):
            return self._finish("draw")
        ai_col = self._ai_move()
        ai_row = self._drop_row(self.board, ai_col)
        self.board[ai_row][ai_col] = "O"
        if self._win(self.board, "O"):
            return self._finish("ai", f"(AI played column {ai_col + 1})")
        if self._full(self.board):
            return self._finish("draw")
        return f"You dropped in column {text}; AI dropped in column {ai_col + 1}."

    def render(self) -> str:
        rows = [" ".join(row) for row in self.board]
        return "\n".join(rows) + "\n1 2 3 4 5 6 7\n" + self.status()


# --------------------------------------------------------------------- reversi
class Reversi(BaseGame):
    id = "reversi"
    DIRS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    WEIGHTS = (
        (4, -3, 2, 2, 2, 2, -3, 4),
        (-3, -4, -1, -1, -1, -1, -4, -3),
        (2, -1, 1, 0, 0, 1, -1, 2),
        (2, -1, 0, 0, 0, 0, -1, 2),
        (2, -1, 0, 0, 0, 0, -1, 2),
        (2, -1, 1, 0, 0, 1, -1, 2),
        (-3, -4, -1, -1, -1, -1, -4, -3),
        (4, -3, 2, 2, 2, 2, -3, 4),
    )

    def __init__(self, rng=None):
        super().__init__(rng)
        self.board = [["." for _ in range(8)] for _ in range(8)]
        self.board[3][3] = self.board[4][4] = "X"
        self.board[3][4] = self.board[4][3] = "O"

    def _flips(self, b, r: int, c: int, mark: str) -> list[tuple[int, int]]:
        if b[r][c] != ".":
            return []
        opp = "O" if mark == "X" else "X"
        out: list[tuple[int, int]] = []
        for dr, dc in self.DIRS:
            line = []
            rr, cc = r + dr, c + dc
            while 0 <= rr < 8 and 0 <= cc < 8 and b[rr][cc] == opp:
                line.append((rr, cc))
                rr += dr
                cc += dc
            if line and 0 <= rr < 8 and 0 <= cc < 8 and b[rr][cc] == mark:
                out.extend(line)
        return out

    def _moves(self, b, mark: str) -> dict[tuple[int, int], list[tuple[int, int]]]:
        return {
            (r, c): self._flips(b, r, c, mark)
            for r in range(8)
            for c in range(8)
            if self._flips(b, r, c, mark)
        }

    def _apply(self, b, r: int, c: int, mark: str, flips) -> None:
        b[r][c] = mark
        for rr, cc in flips:
            b[rr][cc] = mark

    def _counts(self) -> tuple[int, int]:
        x = sum(row.count("X") for row in self.board)
        o = sum(row.count("O") for row in self.board)
        return x, o

    def _ai_turn(self) -> str:
        moves = self._moves(self.board, "O")
        if not moves:
            return "AI has no legal move and passes."
        best = None
        best_val = -10**9
        for (r, c), flips in moves.items():
            val = self.WEIGHTS[r][c] + len(flips) * 0.5
            # small lookahead: prefer moves that don't hand a corner to the player
            before = [row[:] for row in self.board]
            self._apply(self.board, r, c, "O", flips)
            player_corner = sum(
                1 for pr, pc in ((0, 0), (0, 7), (7, 0), (7, 7)) if (self.board[pr][pc] == "X")
            )
            if player_corner:
                val -= 5
            self.board = before
            if val > best_val:
                best_val, best = val, (r, c)
        r, c = best
        self._apply(self.board, r, c, "O", moves[(r, c)])
        return f"AI played {BOARD_COLS[c]}{r + 1}."

    def _settle(self) -> str:
        """Advance AI turns (including consecutive AI moves when X must pass)."""
        notes: list[str] = []
        while not self.done:
            p_moves = self._moves(self.board, "X")
            a_moves = self._moves(self.board, "O")
            if not p_moves and not a_moves:
                x, o = self._counts()
                winner = "you" if x > o else ("ai" if o > x else "draw")
                notes.append(self._finish(winner, f"(You {x} – {o} AI)"))
                break
            if a_moves:
                notes.append(self._ai_turn())
                if self._moves(self.board, "X"):
                    break
                if self._moves(self.board, "O"):
                    notes.append("You have no legal move and pass.")
                continue
            notes.append("AI has no legal move and passes.")
            break
        return " ".join(notes)

    def move(self, raw: str) -> str:
        text = raw.strip().lower().replace(" ", "")
        m = re.fullmatch(r"([a-h])([1-8])", text)
        if not m:
            raise GameError("reversi moves are squares like d3 (columns a-h, rows 1-8 top to bottom).")
        c = BOARD_COLS.index(m.group(1))
        r = int(m.group(2)) - 1
        moves = self._moves(self.board, "X")
        if (r, c) not in moves:
            legal = ", ".join(f"{BOARD_COLS[cc]}{rr + 1}" for rr, cc in sorted(moves))
            raise GameError(f"Illegal move {text}. Legal: {legal or 'none (pass)'}")
        self._apply(self.board, r, c, "X", moves[(r, c)])
        note = f"You played {BOARD_COLS[c]}{r + 1}."
        more = self._settle()
        return note + (f" {more}" if more else "")

    def render(self) -> str:
        lines = ["   a b c d e f g h"]
        for r in range(8):
            lines.append(f"{r + 1}  " + " ".join(self.board[r]))
        x, o = self._counts()
        legal = self._moves(self.board, "X")
        legal_txt = " ".join(f"{BOARD_COLS[c]}{r + 1}" for r, c in sorted(legal))
        tail = self.status() if self.done else f"You X {x} · AI O {o} · legal: {legal_txt or 'none (AI plays)'}"
        lines.append(tail)
        return "\n".join(lines)


# ------------------------------------------------------------------------- nim
class Nim(BaseGame):
    id = "nim"

    def __init__(self, rng=None):
        super().__init__(rng)
        self.heaps = [3, 5, 7]

    def move(self, raw: str) -> str:
        bits = raw.replace(",", " ").split()
        if len(bits) != 2 or not all(b.isdigit() for b in bits):
            raise GameError("nim moves are '<heap> <count>', e.g. 1 2 (heap 1-3).")
        heap, count = int(bits[0]), int(bits[1])
        if not (1 <= heap <= len(self.heaps)):
            raise GameError("Choose heap 1, 2 or 3.")
        if count < 1 or count > self.heaps[heap - 1]:
            raise GameError(f"Heap {heap} has {self.heaps[heap - 1]} token(s).")
        self.heaps[heap - 1] -= count
        if not any(self.heaps):
            return self._finish("you")
        xor = 0
        for h in self.heaps:
            xor ^= h
        if xor:
            for i, h in enumerate(self.heaps):
                target = h ^ xor
                if target < h:
                    self.heaps[i] = target
                    return f"You took {count} from heap {heap}; AI took {h - target} from heap {i + 1}."
        # Losing position for AI: take one from largest non-empty heap.
        i = max((idx for idx, h in enumerate(self.heaps) if h), key=lambda idx: self.heaps[idx])
        self.heaps[i] -= 1
        if not any(self.heaps):
            return self._finish("ai")
        return f"You took {count} from heap {heap}; AI took 1 from heap {i + 1}."

    def render(self) -> str:
        rows = [f"Heap {i + 1}: " + "●" * h + f" ({h})" for i, h in enumerate(self.heaps)]
        return "\n".join(rows) + "\n" + self.status()


# ------------------------------------------------------------------ take 21
class Take21(BaseGame):
    id = "21"

    def __init__(self, rng=None):
        super().__init__(rng)
        self.remaining = 21
        self.history: list[str] = []

    def move(self, raw: str) -> str:
        text = raw.strip().lower()
        text = text.replace("take ", "").strip()
        if not text.isdigit():
            raise GameError("take-21 moves are 1, 2 or 3.")
        take = int(text)
        if take < 1 or take > 3:
            raise GameError("Take 1, 2 or 3 tokens.")
        if take > self.remaining:
            raise GameError(f"Only {self.remaining} token(s) remain.")
        self.remaining -= take
        self.history.append(f"You -{take}")
        if self.remaining == 0:
            return self._finish("you")
        ai_take = None
        for t in (1, 2, 3):
            if t <= self.remaining and (self.remaining - t) % 4 == 0:
                ai_take = t
                break
        if ai_take is None:
            ai_take = min(3, self.remaining)
        self.remaining -= ai_take
        self.history.append(f"AI -{ai_take}")
        if self.remaining == 0:
            return self._finish("ai")
        return f"You took {take}; AI took {ai_take}. {self.remaining} left."

    def render(self) -> str:
        return (
            f"Remaining: {self.remaining}/21\n"
            + ("Replay: " + " · ".join(self.history[-6:]) + "\n" if self.history else "")
            + self.status()
        )


# --------------------------------------------------------- rock paper scissors
class RockPaperScissors(BaseGame):
    id = "rock-paper-scissors"
    BEATS = {"rock": "scissors", "paper": "rock", "scissors": "paper"}
    COUNTER = {"rock": "paper", "paper": "scissors", "scissors": "rock"}
    ALIASES = {"r": "rock", "p": "paper", "s": "scissors"}

    def __init__(self, rng=None):
        super().__init__(rng)
        self.score = [0, 0]
        self.history: list[str] = []

    def _ai_choice(self) -> str:
        if not self.history:
            return "rock"
        counts = {m: self.history.count(m) for m in ("rock", "paper", "scissors")}
        predicted = max(("rock", "paper", "scissors"), key=lambda m: (counts[m], m == self.history[-1]))
        return self.COUNTER[predicted]

    def move(self, raw: str) -> str:
        text = raw.strip().lower()
        text = self.ALIASES.get(text, text)
        if text not in self.BEATS:
            raise GameError("rock-paper-scissors moves: rock, paper, scissors (or r/p/s).")
        ai = self._ai_choice()
        self.history.append(text)
        if text == ai:
            result = f"Both chose {text} — tie."
        elif self.BEATS[text] == ai:
            self.score[0] += 1
            result = f"You: {text} · AI: {ai} — you take the round."
        else:
            self.score[1] += 1
            result = f"You: {text} · AI: {ai} — AI takes the round."
        line = f"{result} Score {self.score[0]}–{self.score[1]}"
        if self.score[0] >= 3:
            return self._finish("you", f"Score {self.score[0]}–{self.score[1]}")
        if self.score[1] >= 3:
            return self._finish("ai", f"Score {self.score[0]}–{self.score[1]}")
        return line

    def render(self) -> str:
        return f"First to 3 · You {self.score[0]} – {self.score[1]} AI\n{self.status()}"


# ------------------------------------------------------------------- mastermind
class Mastermind(BaseGame):
    id = "mastermind"
    COLORS = "ABCDEF"

    def __init__(self, rng=None):
        super().__init__(rng)
        self.secret = "".join(self.rng.choice(self.COLORS) for _ in range(4))
        self.guesses: list[tuple[str, int, int]] = []
        self.max_guesses = 10

    @staticmethod
    def _feedback(secret: str, guess: str) -> tuple[int, int]:
        exact = 0
        secret_left: list[str] = []
        guess_left: list[str] = []
        for s, g in zip(secret, guess):
            if s == g:
                exact += 1
            else:
                secret_left.append(s)
                guess_left.append(g)
        colour = 0
        for ch in guess_left:
            if ch in secret_left:
                colour += 1
                secret_left.remove(ch)
        return exact, colour

    def move(self, raw: str) -> str:
        guess = re.sub(r"[\s-]+", "", raw.strip().upper())
        if len(guess) != 4 or any(ch not in self.COLORS for ch in guess):
            raise GameError("mastermind guesses are 4 letters from A-F, e.g. ABCD.")
        exact, colour = self._feedback(self.secret, guess)
        self.guesses.append((guess, exact, colour))
        line = f"{guess} → ● {exact} exact · ○ {colour} misplaced"
        if exact == 4:
            return self._finish("you", line + f" in {len(self.guesses)} guesses.")
        if len(self.guesses) >= self.max_guesses:
            return self._finish("ai", line + f" — secret was {self.secret}.")
        return line + f" · {self.max_guesses - len(self.guesses)} tries left."

    def render(self) -> str:
        lines = ["Colours: A B C D E F · 4 pegs · 10 tries"]
        for guess, exact, colour in self.guesses:
            lines.append(f"  {guess}  ●{exact} ○{colour}")
        lines.append(self.status())
        return "\n".join(lines)


# ---------------------------------------------------------------------- hangman
class BaseWordGame(BaseGame):
    WORDS: tuple[str, ...] = ()

    def __init__(self, rng=None):
        super().__init__(rng)
        self.word = self.rng.choice(self.WORDS).upper()


class Hangman(BaseWordGame):
    id = "hangman"
    WORDS = (
        "PYTHON", "TERMINAL", "KEYBOARD", "ROBOTICS", "NOTEBOOK", "SNOWFLAKE", "MOUNTAIN",
        "LIBRARY", "CIRCUIT", "PLANET", "DIAMOND", "WHISPER", "JOURNAL", "SATELLITE",
    )
    GALLOWS = ("", "  O", "  O\n  |", "  O\n /|", "  O\n /|\\", "  O\n /|\\\n /", "  O\n /|\\\n / \\")

    def __init__(self, rng=None):
        super().__init__(rng)
        self.guessed: set[str] = set()
        self.wrong = 0
        self.max_wrong = 6

    def move(self, raw: str) -> str:
        text = raw.strip().upper()
        if not text:
            raise GameError("hangman: guess a letter or the whole word.")
        if len(text) > 1:
            if text == self.word:
                self.guessed.update(self.word)
                return self._finish("you", f"The word was {self.word}.")
            if not re.fullmatch(r"[A-Z]+", text):
                raise GameError("hangman: use letters or the whole word.")
            self.wrong += 1
            if self.wrong >= self.max_wrong:
                return self._finish("ai", f"The word was {self.word}.")
            return f"'{text}' is not the word. {self.max_wrong - self.wrong} miss(es) left."
        if not re.fullmatch(r"[A-Z]", text):
            raise GameError("hangman: guess a single letter A-Z or the whole word.")
        if text in self.guessed:
            raise GameError(f"Letter {text} was already guessed.")
        self.guessed.add(text)
        if text in self.word:
            if all(ch in self.guessed for ch in self.word):
                return self._finish("you", f"The word was {self.word}.")
            return f"Yes! {text} is in the word."
        self.wrong += 1
        if self.wrong >= self.max_wrong:
            return self._finish("ai", f"The word was {self.word}.")
        return f"No {text}. {self.max_wrong - self.wrong} miss(es) left."

    def render(self) -> str:
        shown = " ".join(ch if ch in self.guessed or self.done else "_" for ch in self.word)
        missed = " ".join(sorted(ch for ch in self.guessed if ch not in self.word))
        return (
            f"Word: {shown}\n"
            f"Missed: {missed or '—'} · Lives: {self.max_wrong - self.wrong}/{self.max_wrong}\n"
            f"{self.GALLOWS[self.wrong]}\n{self.status()}"
        )


# ----------------------------------------------------------------------- wordle
class Wordle(BaseWordGame):
    id = "wordle"
    WORDS = (
        "CRANE", "SLATE", "ADIEU", "ROBOT", "PLANT", "STONE", "LIGHT", "BRAIN", "HOUSE",
        "WATER", "MUSIC", "TIGER", "CLOUD", "TRAIN", "APPLE", "BEACH", "CHAIR", "DREAM",
    )

    def __init__(self, rng=None):
        super().__init__(rng)
        self.guesses: list[str] = []
        self.max_guesses = 6

    def _score(self, guess: str) -> str:
        marks = ["."] * 5
        remaining = list(self.word)
        for i, ch in enumerate(guess):
            if ch == self.word[i]:
                marks[i] = "G"
                remaining[i] = ""
        for i, ch in enumerate(guess):
            if marks[i] != ".":
                continue
            if ch in remaining:
                marks[i] = "Y"
                remaining[remaining.index(ch)] = ""
        return "".join(marks)

    def move(self, raw: str) -> str:
        guess = re.sub(r"[^A-Za-z]", "", raw).upper()
        if len(guess) != 5:
            raise GameError("wordle guesses must be 5 letters.")
        self.guesses.append(guess)
        score = self._score(guess)
        line = f"{guess}  {score}  (G=green, Y=elsewhere, .=absent)"
        if score == "GGGGG":
            return self._finish("you", f"{guess} in {len(self.guesses)} guesses.")
        if len(self.guesses) >= self.max_guesses:
            return self._finish("ai", f"The word was {self.word}.")
        return line + f" · {self.max_guesses - len(self.guesses)} tries left."

    def render(self) -> str:
        lines = ["G=exact  Y=wrong spot  .=absent  · 6 tries"]
        for guess in self.guesses:
            lines.append(f"  {guess}  {self._score(guess)}")
        lines.append(self.status())
        return "\n".join(lines)


# ----------------------------------------------------------------- number guess
class NumberGuess(BaseGame):
    id = "number-guess"

    def __init__(self, rng=None):
        super().__init__(rng)
        self.number = self.rng.randint(1, 100)
        self.low, self.high = 1, 100
        self.tries = 0
        self.max_tries = 8
        self.notes: list[str] = []

    def move(self, raw: str) -> str:
        text = raw.strip()
        if not text.isdigit():
            raise GameError("number-guess: enter a number from 1 to 100.")
        guess = int(text)
        if not (1 <= guess <= 100):
            raise GameError("number-guess: guesses must be between 1 and 100.")
        self.tries += 1
        if guess == self.number:
            return self._finish("you", f"It was {self.number}! Found in {self.tries} guess(es).")
        if guess < self.number:
            self.low = max(self.low, guess + 1)
            hint = "higher"
        else:
            self.high = min(self.high, guess - 1)
            hint = "lower"
        self.notes.append(f"{guess} → {hint}")
        if self.tries >= self.max_tries:
            return self._finish("ai", f"Out of guesses — the number was {self.number}.")
        return f"{guess} is too low — go higher. ({self.max_tries - self.tries} left)" if hint == "higher" else f"{guess} is too high — go lower. ({self.max_tries - self.tries} left)"

    def render(self) -> str:
        lines = [f"Range: {self.low}–{self.high} · tries: {self.tries}/{self.max_tries}"]
        if self.notes:
            lines.append("Guesses: " + " · ".join(self.notes[-8:]))
        lines.append(self.status())
        return "\n".join(lines)


# ---------------------------------------------------------------- word scramble
class WordScramble(BaseWordGame):
    id = "word-scramble"
    WORDS = (
        "PYTHON", "FRIDAY", "TERMINAL", "ROBOT", "VECTOR", "KERNEL", "ORBIT", "PUZZLE",
        "MATRIX", "SIGNAL", "ROCKET", "CIPHER", "GALAXY", "SENSOR", "ENGINE", "OBJECT",
    )

    def __init__(self, rng=None):
        super().__init__(rng)
        letters = list(self.word)
        for _ in range(30):
            self.rng.shuffle(letters)
            if "".join(letters) != self.word:
                break
        if "".join(letters) == self.word and len(letters) > 1:
            letters.reverse()
        self.scrambled = "".join(letters)
        self.tries = 0
        self.max_tries = 4

    def move(self, raw: str) -> str:
        guess = re.sub(r"[^A-Za-z]", "", raw).upper()
        if not guess:
            raise GameError("word-scramble: enter your guess.")
        self.tries += 1
        if guess == self.word:
            return self._finish("you", f"{self.word} in {self.tries} guess(es).")
        if self.tries >= self.max_tries:
            return self._finish("ai", f"The word was {self.word}.")
        left = self.max_tries - self.tries
        hint = f" (starts with {self.word[0]})" if left <= 2 else ""
        return f"Not '{guess}'. {left} guess(es) left{hint}."

    def render(self) -> str:
        return f"Scrambled: {' '.join(self.scrambled)} ({len(self.word)} letters)\nTries: {self.tries}/{self.max_tries}\n{self.status()}"


# ------------------------------------------------------------------- dice duel
class DiceDuel(BaseGame):
    id = "dice-duel"

    def __init__(self, rng=None):
        super().__init__(rng)
        self.you = 0
        self.ai = 0
        self.turn: str = "you"
        self.turn_total = 0
        self.notes: list[str] = []

    def _ai_turn(self) -> str:
        notes = []
        turn_total = 0
        while True:
            roll = self.rng.randint(1, 6)
            if roll == 1:
                notes.append("AI rolls 1 and loses the turn total.")
                break
            turn_total += roll
            notes.append(f"AI rolls {roll} (turn {turn_total}).")
            if self.ai + turn_total >= 100:
                self.ai += turn_total
                self.turn = "you"
                self.turn_total = 0
                self.notes = notes
                return self._finish("ai", " ".join(notes))
            if turn_total >= 20:
                self.ai += turn_total
                notes.append(f"AI holds at +{turn_total} → AI {self.ai}.")
                break
        self.turn = "you"
        self.turn_total = 0
        self.notes = notes
        if self.done:
            return ""
        return " ".join(notes)

    def move(self, raw: str) -> str:
        action = raw.strip().lower()
        if action in ("r", "roll"):
            roll = self.rng.randint(1, 6)
            if roll == 1:
                self.turn_total = 0
                note = f"You roll 1 — turn total lost. {self._ai_turn()}"
            else:
                self.turn_total += roll
                if self.you + self.turn_total >= 100:
                    self.you += self.turn_total
                    self.turn_total = 0
                    return self._finish("you", f"You rolled {roll} and reached {self.you}!")
                note = f"You roll {roll} (turn total {self.turn_total}). Roll again or hold."
            return note
        if action in ("h", "hold", "bank"):
            self.you += self.turn_total
            note = f"You hold +{self.turn_total} → You {self.you}."
            self.turn_total = 0
            if self.you >= 100:
                return self._finish("you", note)
            ai_note = self._ai_turn()
            return note + (" " + ai_note if ai_note else "")
        raise GameError("dice-duel moves: roll or hold.")

    def render(self) -> str:
        lines = [f"You: {self.you}   AI: {self.ai}   Turn total: {self.turn_total} (target 100)"]
        if self.notes:
            lines.append("Last: " + " ".join(self.notes[-3:]))
        lines.append(self.status() if self.done else ("Your turn: roll or hold" if self.turn == "you" else "AI turn"))
        return "\n".join(lines)


# ------------------------------------------------------------------- blackjack
class Blackjack(BaseGame):
    id = "blackjack"
    VALUES = {
        "A": 11, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
        "10": 10, "J": 10, "Q": 10, "K": 10,
    }

    def __init__(self, rng=None):
        super().__init__(rng)
        deck = [rank for rank in self.VALUES for _ in range(4)]
        self.rng.shuffle(deck)
        self.deck = deck
        self.player = [self._draw(), self._draw()]
        self.dealer = [self._draw(), self._draw()]
        self.revealed = False

    def _draw(self) -> str:
        if not self.deck:
            self.deck = [rank for rank in self.VALUES for _ in range(4)]
            self.rng.shuffle(self.deck)
        return self.deck.pop()

    @classmethod
    def _total(cls, cards: list[str]) -> int:
        total = sum(cls.VALUES[c] for c in cards)
        aces = cards.count("A")
        while total > 21 and aces:
            total -= 10
            aces -= 1
        return total

    def _finish_compare(self) -> str:
        self.revealed = True
        p, d = self._total(self.player), self._total(self.dealer)
        if d > 21:
            return self._finish("you", f"Dealer busts with {d} (you {p}).")
        if p > d:
            return self._finish("you", f"You {p} vs dealer {d}.")
        if p < d:
            return self._finish("ai", f"You {p} vs dealer {d}.")
        return self._finish("draw", f"Both {p}.")

    def move(self, raw: str) -> str:
        action = raw.strip().lower()
        if action in ("h", "hit"):
            self.player.append(self._draw())
            total = self._total(self.player)
            if total > 21:
                self.revealed = True
                return self._finish("ai", f"Bust! You drew {self.player[-1]} → {total}.")
            if total == 21:
                line = f"You hit {self.player[-1]} → 21."
                self.revealed = True
                while self._total(self.dealer) < 17:
                    self.dealer.append(self._draw())
                return line + " " + self._finish_compare()
            return f"You hit {self.player[-1]} → {total}. Hit or stand?"
        if action in ("s", "stand"):
            self.revealed = True
            notes = [f"You stand on {self._total(self.player)}."]
            while self._total(self.dealer) < 17:
                self.dealer.append(self._draw())
                notes.append(f"Dealer draws {self.dealer[-1]}.")
            return " ".join(notes) + " " + self._finish_compare()
        raise GameError("blackjack moves: hit or stand.")

    def render(self) -> str:
        p = self._total(self.player)
        if self.revealed:
            dealer_txt = f"{' '.join(self.dealer)} ({self._total(self.dealer)})"
        else:
            dealer_txt = f"{self.dealer[0]} ?"
        return f"Dealer: {dealer_txt}\nYou:    {' '.join(self.player)} ({p})\n{self.status()}"


# ------------------------------------------------------------------ math duel
class MathDuel(BaseGame):
    id = "math"

    def __init__(self, rng=None):
        super().__init__(rng)
        self.round = 0
        self.total_rounds = 5
        self.you = 0
        self.ai = 0
        self.question = ""
        self.answer = 0
        self._next_question()

    def _next_question(self) -> None:
        op = self.rng.choice(("+", "-", "×"))
        if op == "+":
            a, b = self.rng.randint(12, 99), self.rng.randint(12, 99)
            text, ans = f"{a} + {b}", a + b
        elif op == "-":
            a, b = self.rng.randint(30, 99), self.rng.randint(10, 29)
            text, ans = f"{a} - {b}", a - b
        else:
            a, b = self.rng.randint(3, 12), self.rng.randint(3, 12)
            text, ans = f"{a} × {b}", a * b
        self.question, self.answer = f"{text} = ?", ans

    def move(self, raw: str) -> str:
        text = raw.strip().replace("=", "")
        if not re.fullmatch(r"-?\d+", text):
            raise GameError("math: answer with a whole number.")
        guess = int(text)
        self.round += 1
        if guess == self.answer:
            self.you += 1
            verdict = "Correct!"
        else:
            self.ai += 1
            verdict = f"Wrong — {self.question[:-4]} = {self.answer}."
        if self.round >= self.total_rounds:
            winner = "you" if self.you > self.ai else ("ai" if self.ai > self.you else "draw")
            return self._finish(winner, f"{verdict} Score {self.you}–{self.ai}.")
        self._next_question()
        return f"{verdict} Score {self.you}–{self.ai}. Next: {self.question}"

    def render(self) -> str:
        if self.done:
            return f"Final score: You {self.you} – {self.ai} AI\n{self.status()}"
        return f"Round {self.round + 1}/{self.total_rounds} · Score {self.you}–{self.ai}\n{self.question}\n{self.status()}"


GAME_CLASSES: dict[str, type[BaseGame]] = {
    "tic-tac-toe": TicTacToe,
    "connect-four": ConnectFour,
    "reversi": Reversi,
    "nim": Nim,
    "21": Take21,
    "rock-paper-scissors": RockPaperScissors,
    "mastermind": Mastermind,
    "hangman": Hangman,
    "wordle": Wordle,
    "number-guess": NumberGuess,
    "word-scramble": WordScramble,
    "dice-duel": DiceDuel,
    "blackjack": Blackjack,
    "math": MathDuel,
}


def format_game_list() -> str:
    lines = [f"GAMES VS AI ({len(GAME_INFOS)}) — all run locally, no model tokens needed:"]
    for i, info in enumerate(GAME_INFOS, 1):
        alias = ", ".join(info.aliases[:3])
        lines.append(f"  {i:>2}. {info.id:<18} {info.blurb}")
        lines.append(f"      moves: {info.moves} · aliases: {alias}")
    lines.append("")
    lines.append("Play: /game <id>            start a new game vs AI")
    lines.append("      /game <id> <move>     start and play a move")
    lines.append("      /move <move>          move in the active game")
    lines.append("      /resign               end the active game")
    lines.append("Example: /game tic-tac-toe 5  ·  /game nim 1 2  ·  /game blackjack hit")
    return "\n".join(lines)


class GameManager:
    """Owns the one active game in the TUI and tracks win/loss/draw totals."""

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self.active: BaseGame | None = None
        self.stats = {"played": 0, "wins": 0, "losses": 0, "draws": 0}

    def list_text(self) -> str:
        return format_game_list()

    def info(self, key: str) -> GameInfo:
        info = resolve_game_id(key)
        if info is None:
            raise GameError(f"Unknown game '{key}'. Use /games to list all games.")
        return info

    def start(self, key: str) -> str:
        info = self.info(key)
        game = GAME_CLASSES[info.id](self.rng)
        self.active = game
        return f"New game vs AI: {info.name} — {info.moves}\n{game.render()}"

    def move(self, raw: str) -> str:
        if self.active is None:
            raise GameError("No active game. Start one with /game <id> — see /games.")
        if self.active.done:
            raise GameError(
                f"Game over ({_result_phrase(self.active.winner)}). Start a new one with /game {self.active.id}."
            )
        was_done = self.active.done
        try:
            feedback = self.active.move(raw)
        except GameError:
            raise
        if not was_done and self.active.done:
            self.stats["played"] += 1
            if self.active.winner == "you":
                self.stats["wins"] += 1
            elif self.active.winner == "ai":
                self.stats["losses"] += 1
            else:
                self.stats["draws"] += 1
        if "\n" in feedback:
            merged = feedback
        else:
            merged = feedback + "\n" + self.active.render()
        if self.active.done:
            s = self.stats
            merged += f"\nRecord: {s['wins']}W {s['losses']}L {s['draws']}D"
        return merged

    def play_start(self, key: str, move: str = "") -> str:
        start_text = self.start(key)
        if not move.strip():
            return start_text
        return start_text + "\n" + self.move(move)

    def status_text(self) -> str:
        if self.active is None:
            return "No active game. Use /game <id> or /games to choose."
        return f"Active game: {self.active.id}\n{self.active.render()}"

    def resign(self) -> str:
        if self.active is None:
            raise GameError("No active game to resign.")
        if self.active.done:
            return f"Game already over: {_result_phrase(self.active.winner)}."
        self.active._finish("ai", "(you resigned)")
        self.stats["played"] += 1
        self.stats["losses"] += 1
        return f"Resigned — AI wins. Record: {self.stats['wins']}W {self.stats['losses']}L {self.stats['draws']}D"

    def reset(self) -> None:
        self.active = None
