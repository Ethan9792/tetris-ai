"""
Tetris AI Agent — Greedy Best-First Search with Heuristic Evaluation
=====================================================================
An AI that plays Tetris autonomously by evaluating every possible piece
placement using four weighted heuristics (aggregate height, complete lines,
holes, bumpiness) and selecting the highest-scoring move.

Author: Ethan Michael Cuevas
Originally developed as a BSc Computer Science dissertation project
at Swansea University (2024).

References:
    - Najev, A. (2018) tetris-AI-bot-Python
      https://github.com/AndrejaNajev/tetris-AI-bot-Python
    - Johnson, H., Chang, D. & Nour, I. (2021) An Incremental Approach
      to Creating an Automated Tetris Player
      https://github.com/danielchang2002/tetris_ai
"""

import pygame
import random
import csv
import copy
import numpy as np
import datetime
import argparse
import sys

# ── Constants ─────────────────────────────────────────────────────────

SCREEN_WIDTH = 450
SCREEN_HEIGHT = 600
BLOCK_SIZE = 30
GRID_WIDTH = 10
GRID_HEIGHT = 20
FPS = 12

# Colours (RGB)
BLACK   = (0, 0, 0)
WHITE   = (255, 255, 255)
RED     = (255, 0, 0)
GREEN   = (0, 255, 0)
BLUE    = (0, 0, 255)
YELLOW  = (255, 255, 0)
CYAN    = (0, 255, 255)
MAGENTA = (255, 0, 255)
ORANGE  = (255, 165, 0)

PIECE_COLOURS = [RED, GREEN, BLUE, YELLOW, CYAN, MAGENTA, ORANGE]

# ── Tetromino Shape Definitions ───────────────────────────────────────
# Each piece maps to a list of rotation states (0–3).
# 1 = filled cell, 0 = empty cell.

TETROMINO_SHAPES = {
    'I': [
        [[0,0,0,0],[1,1,1,1],[0,0,0,0],[0,0,0,0]],
        [[0,1,0,0],[0,1,0,0],[0,1,0,0],[0,1,0,0]],
        [[0,0,0,0],[0,0,0,0],[1,1,1,1],[0,0,0,0]],
        [[0,0,1,0],[0,0,1,0],[0,0,1,0],[0,0,1,0]],
    ],
    'J': [
        [[1,0,0],[1,1,1],[0,0,0]],
        [[0,1,0],[0,1,0],[1,1,0]],
        [[0,0,0],[1,1,1],[0,0,1]],
        [[0,1,1],[0,1,0],[0,1,0]],
    ],
    'L': [
        [[0,0,1],[1,1,1],[0,0,0]],
        [[1,1,0],[0,1,0],[0,1,0]],
        [[0,0,0],[1,1,1],[1,0,0]],
        [[0,1,0],[0,1,0],[0,1,1]],
    ],
    'O': [
        [[1,1],[1,1]],
    ],
    'S': [
        [[0,1,1],[1,1,0],[0,0,0]],
        [[1,0,0],[1,1,0],[0,1,0]],
        [[0,0,0],[0,1,1],[1,1,0]],
        [[0,1,0],[0,1,1],[0,0,1]],
    ],
    'T': [
        [[0,1,0],[1,1,1],[0,0,0]],
        [[0,1,0],[1,1,0],[0,1,0]],
        [[0,0,0],[1,1,1],[0,1,0]],
        [[0,1,0],[0,1,1],[0,1,0]],
    ],
    'Z': [
        [[1,1,0],[0,1,1],[0,0,0]],
        [[0,1,0],[1,1,0],[1,0,0]],
        [[0,0,0],[1,1,0],[0,1,1]],
        [[0,0,1],[0,1,1],[0,1,0]],
    ],
}

PIECE_NAMES = list(TETROMINO_SHAPES.keys())


# ── Tetromino (visual representation for Pygame) ─────────────────────

class Tetromino:
    """A falling tetromino piece with position, shape, and colour."""

    def __init__(self, shape):
        self.shape = shape
        self.color = random.choice(PIECE_COLOURS)
        self.x = GRID_WIDTH // 2 - len(shape[0]) // 2
        self.y = 0

    def draw(self, surface):
        for row_idx, row in enumerate(self.shape):
            for col_idx, cell in enumerate(row):
                if cell:
                    rect = (
                        (self.x + col_idx) * BLOCK_SIZE,
                        (self.y + row_idx) * BLOCK_SIZE,
                        BLOCK_SIZE, BLOCK_SIZE
                    )
                    pygame.draw.rect(surface, self.color, rect)
                    pygame.draw.rect(surface, BLACK, rect, 1)

    def draw_at_position(self, surface, px, py):
        """Draw the piece at an arbitrary pixel position (for preview panel)."""
        for row_idx, row in enumerate(self.shape):
            for col_idx, cell in enumerate(row):
                if cell:
                    rect = (px + col_idx * BLOCK_SIZE, py + row_idx * BLOCK_SIZE,
                            BLOCK_SIZE, BLOCK_SIZE)
                    pygame.draw.rect(surface, self.color, rect)
                    pygame.draw.rect(surface, BLACK, rect, 1)

    def move(self, dx, dy, grid):
        if not self.check_collision(dx, dy, grid):
            self.x += dx
            self.y += dy

    def rotate(self, grid):
        rotated = self._get_rotated_shape()
        if not self.check_collision(0, 0, grid, rotated):
            self.shape = rotated

    def _get_rotated_shape(self):
        """Rotate shape 90° clockwise."""
        return [
            [self.shape[y][x] for y in range(len(self.shape))]
            for x in range(len(self.shape[0]) - 1, -1, -1)
        ]

    def check_collision(self, dx, dy, grid, shape=None):
        """Return True if the piece would collide after moving by (dx, dy)."""
        nx, ny = self.x + dx, self.y + dy
        shape = shape or self.shape
        for y, row in enumerate(shape):
            for x, cell in enumerate(row):
                if cell:
                    if not (0 <= nx + x < GRID_WIDTH and 0 <= ny + y < GRID_HEIGHT):
                        return True
                    if grid[ny + y][nx + x]:
                        return True
        return False


# ── Grid (game board) ────────────────────────────────────────────────

class Grid:
    """The 10×20 Tetris game board."""

    def __init__(self):
        self.grid = [[None] * GRID_WIDTH for _ in range(GRID_HEIGHT)]
        self.lines_cleared = 0
        self.start_time = datetime.datetime.now()
        self.end_time = None

    def add_tetromino(self, tetromino):
        """Lock a tetromino into the grid."""
        if tetromino is None:
            return
        for y, row in enumerate(tetromino.shape):
            for x, cell in enumerate(row):
                if cell:
                    self.grid[tetromino.y + y][tetromino.x + x] = tetromino.color

    def clear_lines(self):
        """Remove any fully completed rows and shift everything down."""
        lines_to_clear = [y for y, row in enumerate(self.grid) if all(row)]
        self.lines_cleared += len(lines_to_clear)
        for y in lines_to_clear:
            del self.grid[y]
            self.grid.insert(0, [None] * GRID_WIDTH)

    def is_game_over(self):
        """Game ends if any cell in the top row is filled."""
        return any(self.grid[0])

    def draw(self, surface, next_tetromino):
        """Draw the grid, score, and next-piece preview."""
        # Draw grid cells
        for y, row in enumerate(self.grid):
            for x, cell in enumerate(row):
                rect = (x * BLOCK_SIZE, y * BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE)
                if cell:
                    pygame.draw.rect(surface, cell, rect)
                pygame.draw.rect(surface, BLACK, rect, 1)

        # Draw lines-cleared counter
        self.end_time = datetime.datetime.now()
        font = pygame.font.Font(None, 24)
        label = font.render("Lines", True, BLACK)
        count = font.render(f"  Cleared: {self.lines_cleared}", True, BLACK)
        surface.blit(label, (305, 20))
        surface.blit(count, (305, 40))

        # Draw next-piece preview
        next_tetromino.draw_at_position(surface, GRID_WIDTH * BLOCK_SIZE + 5, 100)


# ── Game State (internal board representation for the AI) ────────────

class GameState:
    """
    Maintains the board as a 2D integer matrix (0 = empty, 2 = filled)
    and tracks piece position/rotation for the AI search.
    """

    def __init__(self):
        self.field = [[0] * GRID_WIDTH for _ in range(GRID_HEIGHT)]
        self.px = 0
        self.py = 0
        self.prot = 0
        self.current_piece = None
        self.next_piece = None

    def update_from_grid(self, grid):
        """Sync internal field from the Pygame grid (None → 0, colour → 2)."""
        for y in range(GRID_HEIGHT):
            for x in range(GRID_WIDTH):
                self.field[y][x] = 0 if grid[y][x] is None else 2

    def fits(self, piece_name, px, py):
        """Return True if the piece overlaps a filled cell or is out of bounds."""
        block = TETROMINO_SHAPES[piece_name][self.prot]
        for y, row in enumerate(block):
            for x, cell in enumerate(row):
                if cell:
                    fy, fx = y + py, x + px
                    if fy < 0 or fy >= GRID_HEIGHT or fx < 0 or fx >= GRID_WIDTH:
                        return True
                    if self.field[fy][fx]:
                        return True
        return False

    def turnright(self):
        if self.current_piece == 'O' or self.prot == 3:
            self.prot = 0
        else:
            self.prot += 1
        return self.prot

    def turnleft(self):
        if self.current_piece == 'O':
            self.prot = 0
        elif self.prot == 0:
            self.prot = 3
        else:
            self.prot -= 1
        return self.prot

    def left(self):
        if self.px > 0:
            self.px -= 1
        return self.px

    def right(self):
        self.px += 1
        return self.px

    def down(self):
        self.py += 1
        return self.py

    def drop(self, piece_name, px, py):
        """Drop piece to lowest valid y-position."""
        while not self.fits(piece_name, px, py):
            py += 1
            self.py += 1
        self.py -= 1
        return self.py


# ── Search Node ──────────────────────────────────────────────────────

class SearchNode:
    """Represents a potential piece placement (rotation, x, y)."""

    def __init__(self):
        self.prot = None
        self.px = None
        self.py = None
        self.parent = None
        self.move = None

    def from_pos(self, state):
        """Initialise from current game state."""
        self.prot = state.prot
        self.px = state.px
        self.py = state.py
        return (self.prot, self.px, self.py)

    def child(self, pos, state, piece, move):
        """Generate a child node by applying a move."""
        self.prot, self.px, self.py = pos[0], pos[1], pos[2]
        self.parent = (self.prot, self.px, self.py)
        self.move = move

        if move == 'left':
            self.px = state.left()
        elif move == 'right':
            self.px = state.right()
        elif move == 'turnleft':
            self.prot = state.turnleft()
        elif move == 'turnright':
            self.prot = state.turnright()
        elif move == 'down':
            self.py = state.down()
        elif move == 'drop':
            self.py = state.drop(piece, self.px, self.py)

        return (self.prot, self.px, self.py)

    def is_legal(self, pos, state, piece):
        """Check if a position causes a collision."""
        block = TETROMINO_SHAPES[piece][pos[0]]
        for y, row in enumerate(block):
            for x, cell in enumerate(row):
                if cell:
                    try:
                        if state.field[y + pos[2]][x + pos[1]]:
                            return True
                    except IndexError:
                        return True
        return False


# ── Heuristic Evaluation Functions ───────────────────────────────────

def _simulate_placement(state, position, piece):
    """
    Place a piece on a deep copy of the field and return the resulting board.
    Common setup shared by all four heuristic functions.
    """
    field = copy.deepcopy(state.field)
    prot, px, py = position
    block = TETROMINO_SHAPES[piece][prot]
    for j, row in enumerate(block):
        for i, val in enumerate(row):
            if val == 1:
                field[j + py][i + px] += 2
    return field


def calc_aggregate_height(state, position, piece):
    """Sum of the height of each column (measured from bottom)."""
    field = _simulate_placement(state, position, piece)
    total = 0
    for col in range(GRID_WIDTH):
        for row in range(GRID_HEIGHT):
            if field[row][col] == 2:
                total += (GRID_HEIGHT - row)
                break
    return total


def calc_complete_lines(state, position, piece):
    """Count how many rows would be fully filled after placement."""
    field = _simulate_placement(state, position, piece)
    return sum(1 for row in field if all(cell == 2 for cell in row))


def calc_holes(state, position, piece):
    """Count empty cells that have at least one filled cell above them."""
    field = _simulate_placement(state, position, piece)
    hole_count = 0
    for x in range(GRID_WIDTH):
        block_found = False
        for y in range(GRID_HEIGHT):
            if field[y][x] == 2:
                block_found = True
            elif block_found and field[y][x] == 0:
                hole_count += 1
    return hole_count


def calc_bumpiness(state, position, piece):
    """Sum of absolute height differences between adjacent columns."""
    field = _simulate_placement(state, position, piece)
    heights = []
    for col in range(GRID_WIDTH):
        col_height = 0
        for row in range(GRID_HEIGHT):
            if field[row][col] == 2:
                col_height = GRID_HEIGHT - row
                break
        heights.append(col_height)
    return sum(abs(heights[i] - heights[i+1]) for i in range(len(heights) - 1))


# ── Move Generator ───────────────────────────────────────────────────

def generate_all_placements(state, piece):
    """
    Build a list of all legal final (rotation, x, y) positions for a piece.

    Process:
        1. Generate all rotation states
        2. For each rotation, slide piece across all valid x-columns
        3. For each (rotation, x), drop to the lowest valid y
    """
    positions = []
    rotations = []

    # Step 1: get all unique rotations
    position = SearchNode().from_pos(state)
    if piece == 'O':
        rotations.append((0, 0, 0))
    else:
        for _ in range(4):
            position = SearchNode().child(position, state, piece, 'turnright')
            if position not in rotations:
                rotations.append(position)

    # Step 2: slide each rotation across all valid x-positions
    all_xy = []
    for rot in rotations:
        # Determine how far right the piece can slide based on shape/rotation
        if piece == 'O' and rot[0] == 0:
            slide_range = 8
        elif piece == 'I' and rot[0] in (0, 2):
            slide_range = 6
        elif piece == 'I' and rot[0] == 1:
            slide_range = 7
        elif rot[0] == 3:
            slide_range = 8
        else:
            slide_range = 7

        pos = rot
        for _ in range(slide_range):
            pos = SearchNode().child(pos, state, piece, 'right')
            all_xy.append(pos)
        state.px = 0

    rotations.extend(all_xy)

    # Step 3: drop each position to its lowest valid y
    final_positions = []
    for pos in rotations:
        drop_trail = []
        while not SearchNode().is_legal(pos, state, piece):
            pos = SearchNode().child(pos, state, piece, 'down')
            drop_trail.append(pos)
        if drop_trail:
            del drop_trail[-1]  # remove the illegal position
        state.prot, state.px, state.py = 0, 0, 0
        if drop_trail:
            final_positions.append(drop_trail[-1])

    return sorted(final_positions)


# ── AI Decision Engine ───────────────────────────────────────────────

def choose_best_placement(positions, state, piece, weights, log_csv=True):
    """
    Evaluate all candidate positions and return the one with the highest
    weighted heuristic score.

    weights = (height_w, lines_w, holes_w, bumpiness_w)
    """
    height_w, lines_w, holes_w, bump_w = weights

    scores = []
    csv_file = f"{piece}_heuristics_data.csv"

    rows_to_write = []
    time_start = datetime.datetime.now()

    for pos in positions:
        h = calc_aggregate_height(state, pos, piece)
        l = calc_complete_lines(state, pos, piece)
        o = calc_holes(state, pos, piece)
        b = calc_bumpiness(state, pos, piece)

        score = (height_w * h) + (lines_w * l) + (holes_w * o) + (bump_w * b)
        scores.append(score)

        time_end = datetime.datetime.now()
        rows_to_write.append([piece, pos, h, l, o, b, score, time_start, time_end])

    if log_csv:
        with open(csv_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Piece', 'Position', 'Height', 'Lines',
                             'Holes', 'Bumpiness', 'Score', 'Start Time', 'End Time'])
            writer.writerows(rows_to_write)

    if scores:
        best_idx = scores.index(max(scores))
        return positions[best_idx]
    return None


# ── Main Game Loop ───────────────────────────────────────────────────

def main(weights):
    """
    Run one complete game of AI-controlled Tetris.

    Args:
        weights: tuple of (height_w, lines_w, holes_w, bumpiness_w)
    """
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Tetris AI — Greedy Best-First Search")
    clock = pygame.time.Clock()

    grid = Grid()
    state = GameState()

    # Spawn first piece
    state.current_piece = random.choice(PIECE_NAMES)
    current_tetromino = Tetromino(TETROMINO_SHAPES[state.current_piece][0])

    state.next_piece = random.choice(PIECE_NAMES)
    next_tetromino = Tetromino(TETROMINO_SHAPES[state.next_piece][0])

    running = True
    while running:
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_LEFT:
                    current_tetromino.move(-1, 0, grid.grid)
                elif event.key == pygame.K_RIGHT:
                    current_tetromino.move(1, 0, grid.grid)
                elif event.key == pygame.K_DOWN:
                    current_tetromino.move(0, 1, grid.grid)
                elif event.key == pygame.K_UP:
                    current_tetromino.rotate(grid.grid)

        if not running:
            break

        # Render
        screen.fill(WHITE)
        grid.draw(screen, next_tetromino)
        current_tetromino.draw(screen)

        # Gravity: move piece down
        if not current_tetromino.check_collision(0, 1, grid.grid):
            current_tetromino.move(0, 1, grid.grid)
        else:
            # Lock piece and check game over
            grid.add_tetromino(current_tetromino)
            grid.clear_lines()

            if grid.is_game_over():
                _show_game_over(screen, grid, weights)
                running = False
                break

            # Advance to next piece
            current_tetromino = Tetromino(TETROMINO_SHAPES[state.next_piece][0])
            state.current_piece = state.next_piece
            state.next_piece = random.choice(PIECE_NAMES)
            next_tetromino = Tetromino(TETROMINO_SHAPES[state.next_piece][0])

            # AI: find and apply the best placement
            state.update_from_grid(grid.grid)
            placements = generate_all_placements(state, state.current_piece)
            if placements:
                best = choose_best_placement(placements, state, state.current_piece, weights)
                if best:
                    _apply_placement(current_tetromino, best, state.current_piece, grid.grid)

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    return grid.lines_cleared


def _apply_placement(tetromino, placement, piece, grid):
    """Rotate and position the tetromino according to the AI's chosen placement."""
    rotation, target_x, _ = placement

    # Apply rotations
    for _ in range(rotation):
        tetromino.rotate(grid)

    # Adjust x-position (I-piece has offset quirks)
    if rotation == 1 and piece == 'I':
        tetromino.x = target_x + 1
    else:
        tetromino.x = target_x

    tetromino.y = 0


def _show_game_over(screen, grid, weights):
    """Display game over screen and log results."""
    font = pygame.font.Font(None, 36)
    text = font.render("Game Over", True, BLACK)
    rect = text.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2))
    screen.blit(text, rect)
    pygame.display.flip()

    # Log results
    with open("Tetris_Results.csv", mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            weights[0], weights[1], weights[2], weights[3],
            grid.lines_cleared, grid.start_time, grid.end_time
        ])

    print(f"Game Over — Lines cleared: {grid.lines_cleared}")
    pygame.time.wait(1500)


# ── Entry Point ──────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tetris AI using Greedy Best-First Search with heuristic weights."
    )
    parser.add_argument("height_weight",  type=float, help="Weight for aggregate height (try -0.51)")
    parser.add_argument("lines_weight",   type=float, help="Weight for complete lines (try 0.76)")
    parser.add_argument("holes_weight",   type=float, help="Weight for holes (try -0.36)")
    parser.add_argument("bumpiness_weight", type=float, help="Weight for bumpiness (try -0.18)")

    args = parser.parse_args()
    weights = (args.height_weight, args.lines_weight, args.holes_weight, args.bumpiness_weight)

    lines = main(weights)
    print(f"Final score: {lines} lines cleared")
