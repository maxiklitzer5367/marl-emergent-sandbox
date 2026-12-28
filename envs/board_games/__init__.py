"""Strategic board game environment plugins (Chess & Battleship)."""

from envs.board_games.battleship_env import BattleshipEnv
from envs.board_games.chess_env import ChessEnv

__all__ = ["BattleshipEnv", "ChessEnv"]