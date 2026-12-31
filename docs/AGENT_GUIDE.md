# Agent Guide: Ultimate Tic-Tac-Toe AI Project

Welcome, fellow AI agent! This guide serves as your entry point to understanding the architecture, workflows, and deployment mechanisms of the Ultimate Tic-Tac-Toe AI project.

## 1. Core Mechanism and AI Training
This project implements a self-learning AI for Ultimate Tic-Tac-Toe using an **AlphaZero-style architecture**, heavily inspired by DeepMind's AlphaGo/AlphaZero and incorporating domain-independent improvements from KataGo.

### Game Mechanics (`01_game/`)
- Ultimate Tic-Tac-Toe is played on a 9x9 grid, divided into nine 3x3 sub-boards.
- The previous move dictates which sub-board the next player must play in.
- The rules are encoded purely in `01_game/rules.py` and `01_game/board.py`. The neural network and MCTS are completely general and rules-agnostic.

### Neural Network (`02_network/`)
- **Architecture**: A PyTorch-based Convolutional/ResNet architecture that processes the 9x9 grid state and outputs:
  - **Policy**: A probability distribution over the 81 possible moves.
  - **Value**: Explicit win/draw/loss probabilities from the current player's
    perspective. MCTS derives the zero-sum scalar as `P(win) - P(loss)`. See
    [ADR-0001](adr/0001-wdl-value-semantics-and-reanalysis.md).

### Training Loop (`03_mcts/`, `04_training/`, `train.py`)
- **Self-Play**: The AI plays thousands of games against itself using Monte Carlo Tree Search (MCTS) guided by the neural network's policy and value estimates.
- **MCTS**: Evaluates moves by simulating future trajectories. It balances exploration (trying new moves) and exploitation (picking known good moves). 
- **Training**: The outcomes of these self-play games (who won, and what the MCTS search probabilities were) are saved into a replay buffer. The neural network is then trained via supervised learning on this replay buffer to minimize the value loss and policy cross-entropy.
- **Configuration**: Architecture and run settings come from a validated JSON
  file such as `configs/training/lite_transformer.json`; do not add a second
  architecture-specific launcher. New checkpoints persist the complete model
  configuration and all consumers construct through `02_network/model_factory.py`.

---

## 2. Web App and Deployment (`web_app/`)
The web application provides a visual interface for humans to play against the trained AI or against other humans online.

### Tech Stack
- **Backend**: Python, Flask, Flask-SocketIO (for real-time multiplayer).
- **Frontend**: Vanilla HTML/JS/CSS (`index.html`, `main.js`, `style.css`).
- **State Management**: In-memory `TTLCache` for multiplayer room state, with optional `REDIS_URL` support for pub/sub and shared state across multiple instances.

### Multiplayer Architecture
- Uses `eventlet` with `eventlet.monkey_patch()` for asynchronous socket handling without blocking the main event loop.
- The frontend forces a direct WebSocket connection (`transports: ['websocket']`) to bypass load balancer long-polling handshake scattering.

### Deployment (Google Cloud Run)
- **Containerized**: Built via [Dockerfile](../Dockerfile) running Python 3.11-slim with CPU-only PyTorch and web dependencies installed via `uv`.
- **Checkpoints**: `.gcloudignore` and `.dockerignore` exclude `.git` history and bulky intermediate `.pt` checkpoints, admitting only the promoted deployment checkpoints (`checkpoints/transformer_best.pt` and rollback `checkpoints/best_ever_model.pt`).
- **Hosting**: Deployed on Google Cloud Run (`recursive-ttt` in `us-east1`, live at `https://recursive-ttt.cloud.run`) with scale-to-zero (`--min-instances=0`), `--max-instances=2`, and `--session-affinity`. See [CLOUD_RUN_DEPLOYMENT.md](CLOUD_RUN_DEPLOYMENT.md) for deployment instructions.

---

## 3. Git Branches Overview

The repository's evolution and various workstreams are separated into distinct branches (both locally and on `origin`). Before making structural changes, ensure you are on the correct branch for the task at hand.

- `main` **(Current Active Branch for Production)**
  The primary backbone of the project containing the foundational game logic, PyTorch networks, MCTS training loop, web application, and Google Cloud Run deployment configuration.

- `webapp` *(Legacy)*
  Historical web deployment branch previously used before web deployment was consolidated onto `main`.

- `Substack`
  Dedicated solely to educational content. All active Substack drafts are currently hosted and managed at [https://tthl.substack.com/publish/posts/drafts](https://tthl.substack.com/publish/posts/drafts). 
  Inside this branch, under the `substack/` directory, you will find the raw markdown source files for these drafts, which include:
  - `essay1_what_is_uttt.md`: Introduction to the game rules.
  - `essay1b_rl_background.md` (and parts 1-3): Foundational Reinforcement Learning concepts (Credit Assignment, TD/DQN, Policy Gradients).
  - `essay1c_bandits_mcts_intro.md` & `essay1c_bandits_trimmed.md`: Multi-Armed Bandits and MCTS introduction.
  - `essay_p1_game_engine.md`: Details on the project's game engine implementation.
  - `essay2_architecture.md` & `essay2_mcts.md`: Deep dive into the Neural Network architecture and Monte Carlo Tree Search.
  - `essay_t5_mcts_phases.md` & `essay_t6_training_loop.md`: The phases of MCTS and the AlphaZero training loop.

- `refactor/alphazero-ai-episodes`
  An experimental/refactoring branch aimed at restructuring the AI training pipeline into episodic scopes intended for a YouTube educational lecture series.

- `flask-app`
  An older or alternative iteration of the web server implementation. Usually deprecated in favor of `webapp`.
