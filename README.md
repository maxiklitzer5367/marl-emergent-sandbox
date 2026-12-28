# MARL Emergent Sandbox

Modulare Multi-Agent Reinforcement Learning (MARL) Sandbox mit MuJoCo-Physik, Zero-Cheating-Vertrag und FastAPI/Three.js Dashboard.

## Tech-Stack
- Python 3.12 | PyTorch (CPU/CUDA) | MuJoCo 4.2 | python-chess
- Pydantic v2 | FastAPI | Uvicorn | WebSockets | SQLite (WAL)
- Frontend: Vanilla ES6+ | Three.js r170 | High-DPI Canvas2D

## Module (envs/)
- hide_and_seek/: 3D-Physik Hide & Seek (Kisten, Barrikaden, Rampen, Raycast-Sichtkegel)
- squid_game/: Custom Morphology Arena (prozedurale Koerper-DNA, RLGL, Glass Bridge, Shrinking Arena, Sprint)
- board_games/chess_env.py: Self-Play Schach (18x8x8, 4168 Aktionen, legale Masken)
- board_games/battleship_env.py: Partial-Observability Schiffe versenken (Bonus-Schuss bei Treffer)

## Core & RL
- core/: Datenvertraege, Config-Schemas, Plugin-Registry, Welford-Normalizer, SQLite-Store, SubprocVecEnv
- rl/: Entity-Attention + Spatial ResNet, CTDE-RolloutBuffer, MAPPO, Elo-League, Evolution/PBT, Atomare Checkpoints

## Start
    .\setup.ps1
    .\start.ps1
