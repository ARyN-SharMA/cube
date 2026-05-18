"""
Cube Solver using trained DQN model.

Provides both greedy solving and beam search for better solutions.
"""

import torch
from typing import List, Tuple, Optional
from pathlib import Path

from .model import DuelingDQN
from .environment import encode_state

try:
    import cube_core
    CUBE_AVAILABLE = True
except ImportError:
    CUBE_AVAILABLE = False


class CubeSolver:
    """
    Solver that uses a trained DQN to solve scrambled cubes.
    """
    
    def __init__(self, model_path: str, device: str = None):
        """
        Initialize solver with a trained model.
        
        Args:
            model_path: Path to saved model checkpoint
            device: Device to run inference on (auto-detect if None)
        """
        if not CUBE_AVAILABLE:
            raise RuntimeError("cube_core not available. Build with 'pip install -e .'")
        
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        
        # Load model
        checkpoint = torch.load(model_path, map_location=self.device)
        
        self.model = DuelingDQN(n_actions=18).to(self.device)
        self.model.load_state_dict(checkpoint["policy_net_state"])
        self.model.eval()
        
        print(f"Loaded model from {model_path}")
        print(f"  Trained for {checkpoint.get('episode', '?')} episodes")
        print(f"  Best solve rate: {checkpoint.get('best_solve_rate', 0):.1%}")
    
    def solve_greedy(
        self,
        cube: "cube_core.Cube",
        max_moves: int = 50,
        verbose: bool = False
    ) -> Tuple[List[int], bool]:
        """
        Solve cube using greedy action selection.
        
        Always picks the action with highest Q-value.
        Fast but may not find optimal solution.
        
        Args:
            cube: Cube instance to solve (will be modified)
            max_moves: Maximum number of moves to attempt
            verbose: Print moves as they're made
        
        Returns:
            (moves, solved): List of move IDs and whether cube was solved
        """
        moves = []
        
        for step in range(max_moves):
            if cube.is_solved():
                if verbose:
                    print(f"Solved in {len(moves)} moves!")
                return moves, True
            
            state = cube.get_state()
            state_tensor = encode_state(state, self.device).unsqueeze(0)
            
            with torch.no_grad():
                q_values = self.model(state_tensor)
                action = q_values.argmax(dim=1).item()
            
            cube.apply_move(action)
            moves.append(action)
            
            if verbose:
                print(f"  Move {len(moves)}: {cube_core.Cube.move_name(action)}")
        
        if verbose:
            print(f"Failed to solve in {max_moves} moves")
        return moves, cube.is_solved()
    
    def solve_beam_search(
        self,
        cube: "cube_core.Cube",
        beam_width: int = 5,
        max_depth: int = 30,
        verbose: bool = False
    ) -> Tuple[List[int], bool]:
        """
        Solve cube using beam search.
        
        Maintains multiple candidate solutions and explores the most promising.
        Slower but finds better solutions.
        
        Args:
            cube: Cube instance (not modified, we work on copies)
            beam_width: Number of candidates to maintain
            max_depth: Maximum search depth
            verbose: Print progress
        
        Returns:
            (moves, solved): Best solution found and whether it solves
        """
        initial_state = tuple(cube.get_state())
        
        # Each beam: (state_tuple, moves, cumulative_q)
        beams = [(initial_state, [], 0.0)]
        
        for depth in range(max_depth):
            if verbose and depth % 5 == 0:
                print(f"  Depth {depth}, beams: {len(beams)}")
            
            candidates = []
            
            for state_tuple, moves, cum_q in beams:
                # Check if solved
                if self._is_solved_state(list(state_tuple)):
                    if verbose:
                        print(f"Found solution at depth {depth}!")
                    # Apply moves to original cube
                    for m in moves:
                        cube.apply_move(m)
                    return moves, True
                
                # Get Q-values for all actions
                state_tensor = encode_state(list(state_tuple), self.device).unsqueeze(0)
                with torch.no_grad():
                    q_values = self.model(state_tensor).squeeze(0)
                
                # Expand all actions
                for action in range(18):
                    # Create new cube with this state and apply action
                    new_cube = cube_core.Cube()
                    new_cube.set_state(list(state_tuple))
                    new_cube.apply_move(action)
                    new_state = tuple(new_cube.get_state())
                    
                    # Avoid immediate reversals
                    if len(moves) > 0:
                        last_move = moves[-1]
                        # If last move and current are inverses, skip
                        if action ^ 1 == last_move:
                            continue
                    
                    new_q = cum_q + q_values[action].item()
                    candidates.append((new_state, moves + [action], new_q))
            
            if not candidates:
                break
            
            # Keep top beam_width candidates by cumulative Q
            candidates.sort(key=lambda x: -x[2])
            beams = candidates[:beam_width]
        
        # Return best beam even if not solved
        best_moves = beams[0][1] if beams else []
        
        # Apply best solution
        for m in best_moves:
            cube.apply_move(m)
        
        return best_moves, cube.is_solved()
    
    def _is_solved_state(self, stickers: List[int]) -> bool:
        """Check if a state represents a solved cube."""
        for face in range(6):
            center = stickers[face * 9 + 4]
            for i in range(9):
                if stickers[face * 9 + i] != center:
                    return False
        return True
    
    def get_q_values(self, cube: "cube_core.Cube") -> List[Tuple[str, float]]:
        """
        Get Q-values for all moves from current state.
        
        Args:
            cube: Current cube state
        
        Returns:
            List of (move_name, q_value) tuples, sorted by Q-value descending
        """
        state = cube.get_state()
        state_tensor = encode_state(state, self.device).unsqueeze(0)
        
        with torch.no_grad():
            q_values = self.model(state_tensor).squeeze(0)
        
        results = []
        for action in range(18):
            move_name = cube_core.Cube.move_name(action)
            q_val = q_values[action].item()
            results.append((move_name, q_val))
        
        results.sort(key=lambda x: -x[1])
        return results


def solve_scramble(
    model_path: str,
    scramble_moves: int = 10,
    method: str = "greedy",
    beam_width: int = 5,
    verbose: bool = True
) -> Tuple[List[str], bool]:
    """
    Convenience function to test the solver.
    
    Args:
        model_path: Path to trained model
        scramble_moves: Number of random moves to scramble
        method: "greedy" or "beam"
        beam_width: Width for beam search
        verbose: Print progress
    
    Returns:
        (move_names, solved): Solution moves and success status
    """
    solver = CubeSolver(model_path)
    
    # Create and scramble cube
    cube = cube_core.Cube()
    cube.scramble(scramble_moves)
    
    if verbose:
        print(f"\nScrambled cube ({scramble_moves} moves):")
        print(cube)
    
    # Solve
    if method == "beam":
        moves, solved = solver.solve_beam_search(cube, beam_width=beam_width, verbose=verbose)
    else:
        moves, solved = solver.solve_greedy(cube, verbose=verbose)
    
    move_names = [cube_core.Cube.move_name(m) for m in moves]
    
    if verbose:
        print(f"\nSolution: {' '.join(move_names)}")
        print(f"Moves: {len(moves)}")
        print(f"Solved: {solved}")
        if solved:
            print("\nFinal cube:")
            print(cube)
    
    return move_names, solved


def interactive_solver(model_path: str):
    """
    Interactive mode for solving cubes.
    """
    solver = CubeSolver(model_path)
    cube = cube_core.Cube()
    
    print("\nInteractive Cube Solver")
    print("Commands:")
    print("  scramble N  - Scramble with N random moves")
    print("  move X      - Apply move X (U, U', D, etc.)")
    print("  solve       - Solve using greedy")
    print("  beam N      - Solve using beam search (width N)")
    print("  qvalues     - Show Q-values for all moves")
    print("  reset       - Reset to solved state")
    print("  show        - Show current cube")
    print("  quit        - Exit")
    print()
    
    while True:
        try:
            cmd = input("> ").strip().lower().split()
            if not cmd:
                continue
            
            if cmd[0] == "quit":
                break
            elif cmd[0] == "reset":
                cube.reset()
                print("Cube reset to solved state")
            elif cmd[0] == "show":
                print(cube)
            elif cmd[0] == "scramble":
                n = int(cmd[1]) if len(cmd) > 1 else 10
                cube.reset()
                cube.scramble(n)
                print(f"Scrambled with {n} moves")
                print(cube)
            elif cmd[0] == "move":
                move_str = cmd[1].upper() if len(cmd) > 1 else ""
                move_map = {name: i for i, name in enumerate(cube_core.MOVE_NAMES)}
                if move_str in move_map:
                    cube.apply_move(move_map[move_str])
                    print(f"Applied {move_str}")
                    print(cube)
                else:
                    print(f"Unknown move: {move_str}")
            elif cmd[0] == "solve":
                moves, solved = solver.solve_greedy(cube, verbose=True)
            elif cmd[0] == "beam":
                width = int(cmd[1]) if len(cmd) > 1 else 5
                moves, solved = solver.solve_beam_search(cube, beam_width=width, verbose=True)
            elif cmd[0] == "qvalues":
                qvals = solver.get_q_values(cube)
                print("\nQ-values (sorted):")
                for name, val in qvals:
                    print(f"  {name:3s}: {val:7.3f}")
            else:
                print(f"Unknown command: {cmd[0]}")
        
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")
    
    print("Goodbye!")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python -m src.solver <model_path> [scramble_moves]")
        sys.exit(1)
    
    model_path = sys.argv[1]
    scramble_moves = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    
    solve_scramble(model_path, scramble_moves, verbose=True)
