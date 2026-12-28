"""Ultra-fast Self-Play Chess environment (python-chess, canonical 18x8x8, exact legal masks)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import chess
import numpy as np

from core.config import BoardGameConfig, deep_merge_dicts
from core.plugin_registry import MARLEnvironment, REGISTRY
from core.types import (
    ActionSpec,
    AgentDescriptor,
    AgentObservation,
    GameCategory,
    ObservationSpec,
    RenderFrame,
    SpaceType,
    StepResult,
)

# Exact bijection action encoding (canonical side-to-move orientation):
#   0..4095    : from_sq * 64 + to_sq (normal moves + Queen promotions)
#   4096..4167 : underpromotions (Knight/Bishop/Rook) from rank 7 -> rank 8
#                4096 + (from_file * 3 + delta_idx) * 3 + promo_idx
#                delta_idx in {0: -1 (left cap), 1: 0 (straight), 2: +1 (right cap)}
NUM_CHESS_ACTIONS = 4096 + 8 * 3 * 3  # 4168
_UNDERPROMOS = (chess.KNIGHT, chess.BISHOP, chess.ROOK)
_PROMO_TO_IDX = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}
_PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
_PIECE_VALUES = {chess.PAWN: 1.0, chess.KNIGHT: 3.0, chess.BISHOP: 3.0, chess.ROOK: 5.0, chess.QUEEN: 9.0, chess.KING: 0.0}
_PIECE_START_COUNTS = {
    chess.PAWN: 8,
    chess.KNIGHT: 2,
    chess.BISHOP: 2,
    chess.ROOK: 2,
    chess.QUEEN: 1,
}


def _flip_sq(sq: int) -> int:
    """Flips board rank (0<->7) while preserving file, keeping side-to-move moving 'upward'."""
    return sq ^ 56


def encode_move(move: chess.Move, flip: bool) -> int:
    f_sq = _flip_sq(move.from_square) if flip else move.from_square
    t_sq = _flip_sq(move.to_square) if flip else move.to_square
    if move.promotion in _PROMO_TO_IDX:
        f_file = chess.square_file(f_sq)
        t_file = chess.square_file(t_sq)
        d_idx = (t_file - f_file) + 1  # -1->0, 0->1, +1->2
        p_idx = _PROMO_TO_IDX[move.promotion]
        return 4096 + (f_file * 3 + d_idx) * 3 + p_idx
    return f_sq * 64 + t_sq


def decode_move(action_idx: int, board: chess.Board, flip: bool) -> Optional[chess.Move]:
    if action_idx < 0 or action_idx >= NUM_CHESS_ACTIONS:
        return None
    if action_idx < 4096:
        f_can = action_idx // 64
        t_can = action_idx % 64
        f_sq = _flip_sq(f_can) if flip else f_can
        t_sq = _flip_sq(t_can) if flip else t_can
        piece = board.piece_at(f_sq)
        promo = None
        if piece is not None and piece.piece_type == chess.PAWN:
            t_rank = chess.square_rank(t_sq)
            if t_rank in (0, 7):
                promo = chess.QUEEN
        cand = chess.Move(f_sq, t_sq, promotion=promo)
        return cand if cand in board.legal_moves else None

    rem = action_idx - 4096
    p_idx = rem % 3
    slot = rem // 3
    f_file = slot // 3
    d_idx = slot % 3
    t_file = f_file + (d_idx - 1)
    if not (0 <= f_file <= 7 and 0 <= t_file <= 7):
        return None
    f_can = chess.square(f_file, 6)
    t_can = chess.square(t_file, 7)
    f_sq = _flip_sq(f_can) if flip else f_can
    t_sq = _flip_sq(t_can) if flip else t_can
    cand = chess.Move(f_sq, t_sq, promotion=_UNDERPROMOS[p_idx])
    return cand if cand in board.legal_moves else None


def encode_board_planes(board: chess.Board, perspective: chess.Color) -> np.ndarray:
    """Encodes exact observable board state as (18, 8, 8) float32 tensor from perspective."""
    planes = np.zeros((18, 8, 8), dtype=np.float32)
    flip = perspective == chess.BLACK
    enemy = not perspective

    for sq, piece in board.piece_map().items():
        c_sq = _flip_sq(sq) if flip else sq
        rank = chess.square_rank(c_sq)
        file_ = chess.square_file(c_sq)
        p_offset = piece.piece_type - 1  # 0..5
        ch = p_offset if piece.color == perspective else (6 + p_offset)
        planes[ch, rank, file_] = 1.0

    # Castling rights
    if board.has_kingside_castling_rights(perspective):
        planes[12].fill(1.0)
    if board.has_queenside_castling_rights(perspective):
        planes[13].fill(1.0)
    if board.has_kingside_castling_rights(enemy):
        planes[14].fill(1.0)
    if board.has_queenside_castling_rights(enemy):
        planes[15].fill(1.0)

    # En passant square
    if board.ep_square is not None:
        ep_can = _flip_sq(board.ep_square) if flip else board.ep_square
        planes[16, chess.square_rank(ep_can), chess.square_file(ep_can)] = 1.0

    # Halfmove draw clock normalized
    planes[17].fill(min(1.0, float(board.halfmove_clock) / 100.0))
    return planes


@REGISTRY.register
class ChessEnv(MARLEnvironment):
    """Fast turn-based Self-Play Chess with exact legal action masking and zero heuristics."""

    ENV_NAME = "board_chess"
    DISPLAY_NAME = "Self-Play Chess Arena"
    CATEGORY = GameCategory.BOARD_GAME
    DESCRIPTION = (
        "Full FIDE-rule Chess via python-chess. Canonical 18x8x8 spatial encoding, "
        "exact 4168-action legal move mask (incl. underpromotions) and pure outcome rewards."
    )
    VERSION = "1.0.0"

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
        env_id: int = 0,
    ) -> None:
        base_cfg = BoardGameConfig().model_dump()
        merged = deep_merge_dicts(base_cfg, config or {})
        merged["env_name"] = self.ENV_NAME
        merged["game_type"] = "chess"
        validated = BoardGameConfig.model_validate(merged).model_dump()
        super().__init__(config=validated, seed=seed, env_id=env_id)

        self.board = chess.Board()
        self._descriptors = {
            "white": AgentDescriptor(
                agent_id="white",
                team_id="white",
                policy_group="chess_white",
                role="White",
                color=(0.94, 0.96, 1.0, 1.0),
            ),
            "black": AgentDescriptor(
                agent_id="black",
                team_id="black",
                policy_group="chess_black",
                role="Black",
                color=(0.24, 0.30, 0.42, 1.0),
            ),
        }
        self._move_san_history: List[str] = []
        self._last_move: Optional[chess.Move] = None
        self._last_san: str = ""
        self._events: List[str] = []
        self._result_text: str = "*"
        self._cum_rewards: Dict[str, float] = {"white": 0.0, "black": 0.0}

    def get_agent_descriptors(self) -> Dict[str, AgentDescriptor]:
        return dict(self._descriptors)

    def get_obs_spec(self, agent_id: str) -> ObservationSpec:
        return ObservationSpec(
            vector_dim=4,
            spatial_shape=(18, 8, 8),
            action_mask_dim=NUM_CHESS_ACTIONS,
            sensor_tags=(
                "board_piece_planes_12",
                "castling_rights_4",
                "en_passant_plane",
                "halfmove_clock_plane",
                "legal_action_mask",
            ),
            zero_cheating_verified=True,
        )

    def get_action_spec(self, agent_id: str) -> ActionSpec:
        return ActionSpec(space_type=SpaceType.DISCRETE, n_discrete=NUM_CHESS_ACTIONS)

    def get_global_state_spec(self) -> Optional[ObservationSpec]:
        return ObservationSpec(
            vector_dim=6,
            sensor_tags=("ctde_turn_check_clock",),
            zero_cheating_verified=True,
        )

    def _active_agent_id(self) -> str:
        return "white" if self.board.turn == chess.WHITE else "black"

    def _build_legal_mask(self, color: chess.Color) -> np.ndarray:
        mask = np.zeros(NUM_CHESS_ACTIONS, dtype=np.float32)
        if self.board.turn != color or self.board.is_game_over():
            # Keep bit 0 as inert safe fallback for waiting player (masked inactive by Trainer)
            mask[0] = 1.0
            return mask
        flip = color == chess.BLACK
        for move in self.board.legal_moves:
            mask[encode_move(move, flip)] = 1.0
        if mask.sum() == 0.0:
            mask[0] = 1.0
        return mask

    def _build_obs_for(self, agent_id: str) -> AgentObservation:
        color = chess.WHITE if agent_id == "white" else chess.BLACK
        spatial = encode_board_planes(self.board, color)
        max_moves = max(1, int(self.config.get("max_moves", 220)))
        vec = np.array(
            [
                1.0 if self.board.turn == color else 0.0,
                1.0 if (self.board.turn == color and self.board.is_check()) else 0.0,
                min(1.0, float(self.step_count) / max_moves),
                1.0 if self.board.is_repetition(2) else 0.0,
            ],
            dtype=np.float32,
        )
        mask = self._build_legal_mask(color)
        return AgentObservation(vector=vec, spatial=spatial, action_mask=mask)

    def get_global_state(self) -> Optional[Dict[str, np.ndarray]]:
        max_moves = max(1, int(self.config.get("max_moves", 220)))
        vec = np.array(
            [
                1.0 if self.board.turn == chess.WHITE else 0.0,
                1.0 if self.board.is_check() else 0.0,
                min(1.0, float(self.step_count) / max_moves),
                min(1.0, float(self.board.halfmove_clock) / 100.0),
                1.0 if self.board.is_repetition(2) else 0.0,
                min(1.0, float(self.board.legal_moves.count()) / 60.0),
            ],
            dtype=np.float32,
        )
        return {"global_state": vec}

    def _build_infos(self) -> Dict[str, Dict[str, Any]]:
        turn_id = self._active_agent_id()
        return {
            "white": {
                "is_turn": (turn_id == "white") and not self.board.is_game_over(),
                "alive": True,
                "legal_moves": self.board.legal_moves.count() if turn_id == "white" else 0,
            },
            "black": {
                "is_turn": (turn_id == "black") and not self.board.is_game_over(),
                "alive": True,
                "legal_moves": self.board.legal_moves.count() if turn_id == "black" else 0,
            },
        }

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, AgentObservation], Dict[str, Any]]:
        if seed is not None:
            self.seed_value = int(seed)
            self.rng = np.random.default_rng(self.seed_value)
        self.episode_count += 1
        self.step_count = 0
        self.sim_time = 0.0
        self.board.reset()
        self._move_san_history.clear()
        self._last_move = None
        self._last_san = ""
        self._result_text = "*"
        self._cum_rewards = {"white": 0.0, "black": 0.0}
        self._events = [f"Game {self.episode_count}: White to move"]

        obs = {"white": self._build_obs_for("white"), "black": self._build_obs_for("black")}
        return obs, self._build_infos()

    def step(self, actions: Dict[str, Any]) -> StepResult:
        rew_cfg = self.config["rewards"]
        max_moves = int(self.config.get("max_moves", 220))
        active_id = self._active_agent_id()
        other_id = "black" if active_id == "white" else "white"
        active_color = self.board.turn
        flip = active_color == chess.BLACK

        raw_action = int(actions.get(active_id, 0))
        move = decode_move(raw_action, self.board, flip)
        rewards = {"white": 0.0, "black": 0.0}
        illegal_fallback = False

        if move is None:
            legal = list(self.board.legal_moves)
            if legal:
                move = legal[int(self.rng.integers(0, len(legal)))]
                rewards[active_id] += float(self.config.get("illegal_move_penalty", -0.5))
                illegal_fallback = True
        cap_val = 0.0
        if move is not None:
            if self.board.is_capture(move):
                if self.board.is_en_passant(move):
                    cap_val = _PIECE_VALUES.get(chess.PAWN, 1.0)
                else:
                    cap_piece = self.board.piece_at(move.to_square)
                    cap_val = _PIECE_VALUES.get(cap_piece.piece_type, 1.0) if cap_piece else 1.0
            san = self.board.san(move)
            self.board.push(move)
            self._last_move = move
            self._last_san = san
            self._move_san_history.append(san)
            self.step_count += 1
            self.sim_time = float(self.step_count)
            step_pen = float(rew_cfg.get("step_penalty", -0.002))
            rewards[active_id] += step_pen
            use_shaping = float(rew_cfg.get("basic_shaping", 0.0)) > 0.0
            if use_shaping and cap_val > 0.0:
                bonus = float(rew_cfg.get("capture_scale", 0.14)) * cap_val
                rewards[active_id] += bonus
                rewards[other_id] -= bonus * 0.65
            if use_shaping and self.board.is_repetition(2):
                rewards[active_id] += float(rew_cfg.get("repetition_penalty", -0.08))
            if self.board.is_check():
                if use_shaping:
                    rewards[active_id] += float(rew_cfg.get("check_bonus", 0.08))
                self._events.append(f"{san} (CHECK!)")
            else:
                self._events.append(f"{active_id}: {san}")

        terminated = {"white": False, "black": False}
        truncated = {"white": False, "black": False}
        winner_team: Optional[str] = None
        done = False

        if self.board.is_game_over(claim_draw=True):
            done = True
            terminated = {"white": True, "black": True}
            outcome = self.board.outcome(claim_draw=True)
            if outcome is None or outcome.winner is None:
                winner_team = "draw"
                self._result_text = "1/2-1/2 (Draw)"
                draw_r = float(rew_cfg.get("draw", 0.0)) + float(self.config.get("draw_penalty", 0.0))
                rewards["white"] += draw_r
                rewards["black"] += draw_r
                self._events.append("Draw!")
            elif outcome.winner == chess.WHITE:
                winner_team = "white"
                self._result_text = "1-0 (White wins)"
                rewards["white"] += float(rew_cfg.get("win", 1.0))
                rewards["black"] += float(rew_cfg.get("loss", -1.0))
                self._events.append("CHECKMATE! White wins")
            else:
                winner_team = "black"
                self._result_text = "0-1 (Black wins)"
                rewards["black"] += float(rew_cfg.get("win", 1.0))
                rewards["white"] += float(rew_cfg.get("loss", -1.0))
                self._events.append("CHECKMATE! Black wins")
        elif self.step_count >= max_moves:
            done = True
            truncated = {"white": True, "black": True}
            winner_team = "draw"
            self._result_text = "1/2-1/2 (Move limit)"
            draw_r = float(rew_cfg.get("draw", 0.0)) + float(self.config.get("draw_penalty", -0.45))
            rewards["white"] += draw_r
            rewards["black"] += draw_r
            self._events.append("Move limit reached (Draw)")

        self._cum_rewards["white"] += rewards["white"]
        self._cum_rewards["black"] += rewards["black"]

        obs = {"white": self._build_obs_for("white"), "black": self._build_obs_for("black")}
        g_payload = self.get_global_state()
        return StepResult(
            observations=obs,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
            infos=self._build_infos(),
            global_state=g_payload["global_state"] if g_payload else None,
            episode_done=done,
            episode_metrics={
                "winner_team": winner_team,
                "halfmoves": self.step_count,
                "result": self._result_text,
                "illegal_fallback": illegal_fallback,
                "mover": active_id,
                "waiting": other_id,
            },
        )

    def _compute_captured_pieces(self) -> Tuple[List[str], List[str]]:
        cap_white_lost: List[str] = []
        cap_black_lost: List[str] = []
        for pt, start_n in _PIECE_START_COUNTS.items():
            w_cur = len(self.board.pieces(pt, chess.WHITE))
            b_cur = len(self.board.pieces(pt, chess.BLACK))
            sym = chess.piece_symbol(pt)
            cap_white_lost.extend([sym.upper()] * max(0, start_n - w_cur))
            cap_black_lost.extend([sym.lower()] * max(0, start_n - b_cur))
        return cap_white_lost, cap_black_lost

    def build_render_frame(
        self,
        include_rays: bool = True,
        detail_level: str = "full",
    ) -> RenderFrame:
        grid: List[List[Optional[str]]] = [[None for _ in range(8)] for _ in range(8)]
        for sq, piece in self.board.piece_map().items():
            r = 7 - chess.square_rank(sq)  # row 0 = rank 8 (top of canvas)
            c = chess.square_file(sq)
            grid[r][c] = piece.symbol()

        last_move_dict = None
        if self._last_move is not None:
            last_move_dict = {
                "from": chess.square_name(self._last_move.from_square),
                "to": chess.square_name(self._last_move.to_square),
                "from_rc": [7 - chess.square_rank(self._last_move.from_square), chess.square_file(self._last_move.from_square)],
                "to_rc": [7 - chess.square_rank(self._last_move.to_square), chess.square_file(self._last_move.to_square)],
                "san": self._last_san,
            }

        check_rc = None
        if self.board.is_check():
            k_sq = self.board.king(self.board.turn)
            if k_sq is not None:
                check_rc = [7 - chess.square_rank(k_sq), chess.square_file(k_sq)]

        w_lost, b_lost = self._compute_captured_pieces()
        turn_label = "White" if self.board.turn == chess.WHITE else "Black"

        return RenderFrame(
            env_id=self.env_id,
            env_name=self.ENV_NAME,
            category=self.CATEGORY,
            episode=self.episode_count,
            step=self.step_count,
            max_steps=int(self.config.get("max_moves", 220)),
            sim_time=self.sim_time,
            phase=f"{turn_label} to move" if self._result_text == "*" else self._result_text,
            board_state={
                "game_type": "chess",
                "fen": self.board.fen(),
                "turn": "white" if self.board.turn == chess.WHITE else "black",
                "grid": grid,
                "last_move": last_move_dict,
                "in_check": self.board.is_check(),
                "check_rc": check_rc,
                "move_history": self._move_san_history[-16:],
                "captured_by_black": w_lost,
                "captured_by_white": b_lost,
                "legal_moves_count": self.board.legal_moves.count(),
                "result": self._result_text,
                "fullmove_number": self.board.fullmove_number,
            },
            agents_hud=[
                {
                    "agent_id": "white",
                    "role": "White",
                    "active": self.board.turn == chess.WHITE,
                    "reward": round(self._cum_rewards["white"], 3),
                },
                {
                    "agent_id": "black",
                    "role": "Black",
                    "active": self.board.turn == chess.BLACK,
                    "reward": round(self._cum_rewards["black"], 3),
                },
            ],
            events=self._events[-8:],
        )

    def get_state_snapshot(self) -> Dict[str, Any]:
        snap = super().get_state_snapshot()
        snap.update(
            {
                "fen": self.board.fen(),
                "history": list(self._move_san_history),
                "result_text": self._result_text,
            }
        )
        return snap

    def load_state_snapshot(self, snapshot: Dict[str, Any]) -> None:
        super().load_state_snapshot(snapshot)
        if "fen" in snapshot:
            self.board.set_fen(snapshot["fen"])
        self._move_san_history = list(snapshot.get("history", []))
        self._result_text = str(snapshot.get("result_text", "*"))

    def reconfigure(self, config_patch: Dict[str, Any]) -> None:
        merged = deep_merge_dicts(self.config, config_patch)
        merged["env_name"] = self.ENV_NAME
        merged["game_type"] = "chess"
        self.config = BoardGameConfig.model_validate(merged).model_dump()
        self.reset()