"""Playable local games vs deterministic AI: engine + GameManager coverage."""
from __future__ import annotations

import random

import pytest

from friday.games import (
    GAME_INFOS,
    Blackjack,
    ConnectFour,
    DiceDuel,
    GameError,
    GameManager,
    Hangman,
    Mastermind,
    MathDuel,
    Nim,
    NumberGuess,
    Reversi,
    RockPaperScissors,
    Take21,
    TicTacToe,
    WordScramble,
    Wordle,
    format_game_list,
    resolve_game_id,
)


def test_game_registry_lists_fourteen_games_and_aliases():
    assert len(GAME_INFOS) >= 14
    text = format_game_list()
    assert "GAMES VS AI" in text
    assert "/game <id>" in text and "/move <move>" in text and "/resign" in text
    for info in GAME_INFOS:
        assert info.id in text
        assert resolve_game_id(info.id) is info
        for alias in info.aliases:
            assert resolve_game_id(alias) is info
    assert resolve_game_id("tic tac toe").id == "tic-tac-toe"
    assert resolve_game_id("rock paper scissors").id == "rock-paper-scissors"
    assert resolve_game_id("not-a-game") is None


@pytest.mark.parametrize("info", GAME_INFOS, ids=[i.id for i in GAME_INFOS])
def test_every_game_starts_renders_and_owns_an_active_board(info):
    gm = GameManager(seed=7)
    start = gm.start(info.id)
    assert info.name in start
    assert gm.active is not None and gm.active.id == info.id
    assert gm.active.done is False
    board = gm.active.render()
    assert board.strip()
    assert info.id in gm.status_text()
    # Every game rejects an empty move without crashing the manager.
    with pytest.raises(GameError):
        gm.move("")


def test_tic_tac_toe_minimax_ai_never_loses_and_validates():
    gm = GameManager(seed=1)
    gm.start("tic-tac-toe")
    with pytest.raises(GameError, match="cells 1-9"):
        gm.move("10")
    first = gm.move("5")
    assert "AI played" in first
    assert "X" in gm.active.render() and "O" in gm.active.render()
    taken = [i + 1 for i, c in enumerate(gm.active.board) if c == "X"][0]
    with pytest.raises(GameError, match="already taken"):
        gm.move(str(taken))
    # Pick the first open cell at every turn; perfect AI must never lose.
    while not gm.active.done:
        open_cell = next(i + 1 for i, c in enumerate(gm.active.board) if c == " ")
        gm.move(str(open_cell))
    assert gm.active.winner in ("ai", "draw")
    assert gm.stats["losses"] + gm.stats["draws"] == 1
    assert gm.start("tic-tac-toe").startswith("New game vs AI")


def test_tic_tac_toe_ai_takes_winning_cell():
    game = TicTacToe(rng=random.Random(2))
    # X at 1 and 5; O at 7 and 8. Player takes 2 (no win); AI must take 9 to win.
    game.board = ["X", " ", " ", " ", "X", " ", "O", "O", " "]
    game.move("2")
    assert game.done and game.winner == "ai" and game.board[8] == "O"


def test_connect_four_gravity_full_column_and_ai_lookahead():
    game = ConnectFour(rng=random.Random(4))
    msg = game.move("4")
    assert "column 4" in msg
    assert game.board[5][3] == "X"
    assert any("O" in row for row in game.board)
    with pytest.raises(GameError, match="columns 1-7"):
        game.move("8")
    # Fill one column, then trying to drop there is rejected even if board not full.
    for r in range(6):
        game.board[r][0] = "X"
    with pytest.raises(GameError, match="Column 1 is full"):
        game.move("1")
    # A vertical/horizontal win is detected.
    game2 = ConnectFour(rng=random.Random(5))
    for col in range(4):
        game2.board[5][col] = "X"
    assert game2._win(game2.board, "X") is True


def test_reversi_legal_moves_flip_discs_and_play_to_finish():
    gm = GameManager(seed=11)
    gm.start("reversi")
    with pytest.raises(GameError, match="Illegal move"):
        gm.move("d3")
    flips = gm.active._moves(gm.active.board, "X")
    assert (2, 4) in flips and (3, 4) in flips[(2, 4)]
    board_before = [row[:] for row in gm.active.board]
    out = gm.move("e3")
    assert "You played e3" in out
    assert gm.active.board != board_before
    assert gm.active.board[2][4] == "X"
    assert sum(row.count("O") for row in gm.active.board) >= 2
    # Continue with the first legal move until the board settles.
    while not gm.active.done:
        legal = sorted(gm.active._moves(gm.active.board, "X"))
        assert legal, "settle() must leave a player move available or finish"
        r, c = legal[0]
        gm.move(f"{'abcdefgh'[c]}{r + 1}")
    assert gm.active.done and gm.active.winner in ("you", "ai", "draw")
    assert gm.stats["played"] == 1


def test_nim_xor_strategy_and_validation():
    game = Nim(rng=random.Random(1))
    assert game.heaps == [3, 5, 7]
    msg = game.move("1 2")
    # After [1,5,7] the AI zeroes the XOR by taking 3 from heap 3.
    assert game.heaps == [1, 5, 4]
    assert "AI took 3 from heap 3" in msg
    with pytest.raises(GameError, match="heap"):
        game.move("9 1")
    with pytest.raises(GameError, match="Heap 2 has 5"):
        game.move("2 6")
    with pytest.raises(GameError, match="<heap> <count>"):
        game.move("nonsense")


def test_take_21_winning_strategy_and_errors():
    gm = GameManager(seed=2)
    gm.start("21")
    with pytest.raises(GameError, match="1, 2 or 3"):
        gm.move("4")
    # Player takes 1 each turn, leaving multiples of four to the AI.
    while not gm.active.done:
        gm.move("1")
    assert gm.active.done and gm.active.winner == "you"
    assert gm.stats["wins"] == 1
    with pytest.raises(GameError, match="Game over"):
        gm.move("1")


def test_rock_paper_scissors_counter_ai_best_of_five():
    game = RockPaperScissors(rng=random.Random(3))
    first = game.move("rock")
    assert "tie" in first and "Score 0–0" in first
    game = RockPaperScissors(rng=random.Random(3))
    with pytest.raises(GameError, match="rock, paper, scissors"):
        game.move("lizard")
    results = []
    while not game.done:
        results.append(game.move("rock"))
    assert game.done and game.winner in ("ai", "you")
    assert game.score[0] >= 3 or game.score[1] >= 3
    assert any("Score" in r or "you take" in r or "AI takes" in r for r in results)


def test_mastermind_feedback_and_solve():
    game = Mastermind(rng=random.Random(5))
    with pytest.raises(GameError, match="4 letters"):
        game.move("ABC")
    with pytest.raises(GameError, match="A-F"):
        game.move("ZZZZ")
    game.secret = "ACDF"
    fed = game.move("ABCD")
    assert "ABCD" in fed and "exact" in fed and "misplaced" in fed
    assert len(game.guesses) == 1
    msg = game.move(game.secret)
    assert game.done and game.winner == "you" and "in 2 guesses" in msg


def test_hangman_win_lose_duplicate_and_whole_word():
    gm = GameManager(seed=6)
    gm.start("hangman")
    word = gm.active.word
    with pytest.raises(GameError, match="single letter"):
        gm.move("1")
    first = word[0]
    assert first in gm.move(first)
    with pytest.raises(GameError, match="already guessed"):
        gm.move(first)
    for ch in sorted(set(word) - {first}):
        msg = gm.move(ch)
    assert gm.active.done and gm.active.winner == "you"
    assert "The word was" in msg
    # Wrong whole-word guess costs a miss; six misses lose.
    game = Hangman(rng=random.Random(6))
    for _ in range(5):
        game.move("ZZZZ")
    msg = game.move("ZZZZ")
    assert game.done and game.winner == "ai" and "The word was" in msg
    game2 = Hangman(rng=random.Random(6))
    assert game2.done is False
    msg2 = game2.move(game2.word)
    assert game2.done and game2.winner == "you" and game2.word in msg2


def test_wordle_scoring_win_and_loss():
    game = Wordle(rng=random.Random(7))
    with pytest.raises(GameError, match="5 letters"):
        game.move("ABC")
    score = game._score(game.word)
    assert score == "GGGGG"
    wrong = "ZZZZZ" if game.word != "ZZZZZ" else "QQQQQ"
    msg = game.move(wrong)
    assert len(game.guesses) == 1 and "tries left" in msg
    msg = game.move(game.word)
    assert game.done and game.winner == "you" and "in 2 guesses" in msg
    game2 = Wordle(rng=random.Random(8))
    for _ in range(6):
        game2.move("ZZZZZ")
    assert game2.done and game2.winner == "ai"
    assert "ZZZZZ" in game2.render()


def test_number_guess_higher_lower_win_and_out_of_tries():
    gm = GameManager(seed=9)
    gm.start("number-guess")
    gm.active.number = 50
    with pytest.raises(GameError, match="between 1 and 100"):
        gm.move("0")
    with pytest.raises(GameError, match="between 1 and 100"):
        gm.move("101")
    assert "higher" in gm.move("40")
    assert "lower" in gm.move("60")
    msg = gm.move("50")
    assert gm.active.done and gm.active.winner == "you" and "50" in msg
    game = NumberGuess(rng=random.Random(9))
    game.number = 100
    for _ in range(8):
        last = game.move("1")
    assert game.done and game.winner == "ai" and "100" in last


def test_word_scramble_win_and_loss():
    game = WordScramble(rng=random.Random(10))
    assert len(game.scrambled) == len(game.word)
    assert game.scrambled != game.word
    scrambled = game.scrambled
    with pytest.raises(GameError, match="enter your guess"):
        game.move("!!!")
    msg = game.move("NOTTHEWORD")
    assert "left" in msg
    game.move(scrambled)  # still not the answer (unless coincidence)
    msg = game.move(game.word)
    assert game.done and game.winner == "you" and "guess" in msg
    game2 = WordScramble(rng=random.Random(11))
    for _ in range(4):
        last = game2.move("WRONG")
    assert game2.done and game2.winner == "ai" and game2.word in last


def test_dice_duel_roll_hold_bust_and_target():
    game = DiceDuel(rng=random.Random(12))
    with pytest.raises(GameError, match="roll or hold"):
        game.move("cheat")
    # Deterministic RNG: 1 causes bust.
    class Fixed:
        def randint(self, a, b):
            return 1

    game.rng = Fixed()
    msg = game.move("roll")
    assert "roll 1" in msg and game.turn_total == 0
    game.rng = random.Random(13)
    game.turn_total = 12
    msg = game.move("hold")
    assert "You hold +12" in msg and game.turn_total == 0
    game.you = 100
    msg = game.move("hold")
    assert game.done and game.winner == "you"
    # AI can finish at 100 too.
    game2 = DiceDuel(rng=random.Random(14))
    game2.ai = 95
    class Six:
        def randint(self, a, b):
            return 6
    game2.rng = Six()
    game2.move("hold")
    assert game2.done and game2.winner == "ai"


def test_blackjack_hit_bust_stand_dealer_bust_and_invalid():
    game = Blackjack(rng=random.Random(15))
    assert "Dealer:" in game.render() and "You:" in game.render()
    with pytest.raises(GameError, match="hit or stand"):
        game.move("split")
    # Bust on hit.
    game.player = ["10", "6"]
    game.deck = ["10"]
    msg = game.move("hit")
    assert game.done and game.winner == "ai" and "Bust" in msg
    # Dealer bust on stand.
    game2 = Blackjack(rng=random.Random(16))
    game2.player = ["10", "10"]
    game2.dealer = ["10", "6"]
    game2.deck = ["10"]
    msg = game2.move("stand")
    assert game2.done and game2.winner == "you" and "Dealer busts" in msg
    assert game2.revealed is True
    # Ace soft total handling.
    assert Blackjack._total(["A", "A", "9"]) == 21
    assert Blackjack._total(["A", "10"]) == 21


def test_math_duel_five_rounds_win_and_wrong_answers():
    gm = GameManager(seed=17)
    gm.start("math")
    with pytest.raises(GameError, match="whole number"):
        gm.move("abc")
    for _ in range(5):
        ans = gm.active.answer
        gm.move(str(ans))
    assert gm.active.done and gm.active.winner == "you"
    assert gm.stats["wins"] == 1
    game = MathDuel(rng=random.Random(18))
    for _ in range(5):
        game.move(str(game.answer + 99999))
    assert game.done and game.winner == "ai"
    assert "Final score" in game.render()


def test_manager_resign_no_active_unknown_and_play_start():
    gm = GameManager(seed=19)
    with pytest.raises(GameError, match="No active game"):
        gm.move("1")
    with pytest.raises(GameError, match="No active game"):
        gm.resign()
    with pytest.raises(GameError, match="Unknown game"):
        gm.start("does-not-exist")
    out = gm.play_start("ttt", "5")
    assert "Tic-Tac-Toe" in out and "AI played" in out
    assert gm.resign().startswith("Resigned")
    assert gm.stats == {"played": 1, "wins": 0, "losses": 1, "draws": 0}
    assert "already over" in gm.resign()
    # Starting + moving a second game works and records outcomes only at finish.
    gm.start("number-guess")
    gm.active.number = 42
    out = gm.move("42")
    assert "You win" in out and "Record:" in out
    assert gm.stats["played"] == 2 and gm.stats["wins"] == 1
    gm.reset()
    assert gm.active is None
