# Tetris AI Agent — Greedy Best-First Search

An autonomous Tetris player that uses **Greedy Best-First Search** with four **weighted heuristics** to evaluate every possible piece placement and choose the optimal move in real-time.

Built from scratch in Python with Pygame — no external AI frameworks or libraries.

## How It Works

Each time a new tetromino spawns, the AI:

1. **Generates all legal placements** — every combination of rotation (0–3) × horizontal position × drop height
2. **Scores each placement** using four heuristics:
   - **Aggregate Height** — sum of all column heights (lower = better)
   - **Complete Lines** — rows that would be cleared (higher = better)
   - **Holes** — empty cells buried under filled cells (fewer = better)
   - **Bumpiness** — height variation between adjacent columns (smoother = better)
3. **Selects the highest-scoring move** and executes it

The scoring formula:

```
score = (w₁ × height) + (w₂ × lines) + (w₃ × holes) + (w₄ × bumpiness)
```

Where `w₁, w₂, w₃, w₄` are tunable weights passed as command-line arguments.

## Quick Start

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/tetris-ai.git
cd tetris-ai

# Install dependencies
pip install -r requirements.txt

# Run with the best-performing weights
python tetris_ai.py -0.51 0.76 -0.36 -0.18
```

## Usage

### Single game with custom weights

```bash
python tetris_ai.py <height_weight> <lines_weight> <holes_weight> <bumpiness_weight>
```

**Example — known-good weights from El-Tetris research:**
```bash
python tetris_ai.py -0.510066 0.760666 -0.35663 -0.184483
```

Negative weights penalise the metric; positive weights reward it.

### Batch testing

Run multiple weight combinations from a CSV file:

```bash
python run_tests.py                         # uses TEST_CASES.csv
python run_tests.py --file TEST_CASESpaper.csv  # uses custom file
```

Results (lines cleared, timestamps) are appended to `Tetris_Results.csv`.

### Test case format

CSV with four columns:

```csv
HEIGHT,LINES,HOLES,BUMPINESS
-0.910066,0.360666,-0.75663,-0.584483
```

## Project Structure

```
tetris-ai/
├── tetris_ai.py        # Main game + AI engine (~400 lines)
├── run_tests.py        # Batch test runner
├── TEST_CASES.csv      # Default weight set
├── TEST_CASESpaper.csv # Extended weight variations for experiments
├── requirements.txt
├── .gitignore
└── README.md
```

## Architecture

| Component | Description |
|---|---|
| `Tetromino` | Visual piece rendering and collision detection |
| `Grid` | 10×20 game board — tracks placed blocks, clears lines |
| `GameState` | Internal integer matrix (0/2) used by the AI search |
| `SearchNode` | Represents a candidate placement in the search tree |
| `generate_all_placements()` | Enumerates every legal final position for a piece |
| `choose_best_placement()` | Evaluates all positions via weighted heuristics |
| `calc_*` functions | Four heuristic evaluation functions |

## Key Results

| Weight Set | Avg Lines Cleared | Notes |
|---|---|---|
| (-0.51, 0.76, -0.36, -0.18) | Highest | Balanced penalty/reward across all four heuristics |
| (-0.91, 0.36, -0.76, -0.58) | High | Aggressive height/hole penalisation |
| (0, 0.76, 0, 0) | Low | Lines-only: ignores board state, collapses quickly |

Negative height and hole weights are critical — the AI must be penalised for building tall, holey stacks to perform well.

## Controls

The AI plays automatically, but you can also interact:
- **←/→** Move piece left/right
- **↑** Rotate piece
- **↓** Soft drop

## Tech Stack

- **Python 3.10+**
- **Pygame** — game rendering and input
- **NumPy** — numerical operations
- **Pandas** — CSV handling for batch tests

## Background

This project was developed as a BSc Computer Science dissertation at Swansea University (2024), exploring how heuristic-based search algorithms perform in real-time decision-making environments. The full dissertation compares this approach against alternative methods (genetic algorithms, reinforcement learning, Monte Carlo tree search) documented in the literature.

## Future Improvements

- [ ] **Two-step lookahead** — evaluate placements considering the next piece (already in state)
- [ ] **Genetic algorithm weight tuning** — evolve optimal weights instead of manual search
- [ ] **Headless mode** — run without Pygame display for faster batch testing
- [ ] **Reinforcement learning comparison** — train a DQN agent on the same environment

## License

MIT
