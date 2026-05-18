#!/usr/bin/env python3
"""
Solver entry point for Rubik's Cube DQN Solver.

Usage:
    python solve.py model.pt                    # Solve random 10-move scramble
    python solve.py model.pt --scramble 15      # Solve 15-move scramble
    python solve.py model.pt --beam 10          # Use beam search width 10
    python solve.py model.pt --interactive      # Interactive mode

Examples:
    # Solve with greedy (fast)
    python solve.py checkpoints/best_model.pt
    
    # Solve harder scramble with beam search (better solutions)
    python solve.py checkpoints/best_model.pt --scramble 20 --beam 10
    
    # Interactive mode for testing
    python solve.py checkpoints/best_model.pt --interactive
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


def main():
    parser = argparse.ArgumentParser(
        description="Solve Rubik's Cube using trained DQN",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        "model", type=str,
        help="Path to trained model checkpoint"
    )
    parser.add_argument(
        "--scramble", "-s", type=int, default=10,
        help="Number of scramble moves (default: 10)"
    )
    parser.add_argument(
        "--beam", "-b", type=int, default=0,
        help="Beam search width (0 for greedy, default: 0)"
    )
    parser.add_argument(
        "--interactive", "-i", action="store_true",
        help="Run in interactive mode"
    )
    parser.add_argument(
        "--count", "-n", type=int, default=1,
        help="Number of solves to attempt (for benchmarking)"
    )
    parser.add_argument(
        "--quiet", "-q", action="store_true",
        help="Minimal output"
    )
    
    args = parser.parse_args()
    
    # Check for cube_core
    try:
        import cube_core
    except ImportError:
        print("ERROR: cube_core not found!")
        print("Please build the C++ module first:")
        print("  pip install -e .")
        sys.exit(1)
    
    # Check model exists
    if not Path(args.model).exists():
        print(f"ERROR: Model not found: {args.model}")
        sys.exit(1)
    
    from src.solver import CubeSolver, interactive_solver
    
    if args.interactive:
        interactive_solver(args.model)
        return
    
    # Load solver
    solver = CubeSolver(args.model)
    
    # Run solves
    solved_count = 0
    total_moves = 0
    
    for i in range(args.count):
        cube = cube_core.Cube()
        cube.scramble(args.scramble)
        
        if not args.quiet and args.count == 1:
            print(f"\nScrambled cube ({args.scramble} moves):")
            print(cube)
        
        # Solve
        if args.beam > 0:
            moves, solved = solver.solve_beam_search(
                cube, 
                beam_width=args.beam, 
                verbose=not args.quiet and args.count == 1
            )
        else:
            moves, solved = solver.solve_greedy(
                cube, 
                verbose=not args.quiet and args.count == 1
            )
        
        if solved:
            solved_count += 1
            total_moves += len(moves)
        
        if not args.quiet and args.count == 1:
            move_names = [cube_core.Cube.move_name(m) for m in moves]
            print(f"\nSolution: {' '.join(move_names)}")
            print(f"Moves: {len(moves)}")
            print(f"Solved: {solved}")
            if solved:
                print("\nFinal cube (should be solved):")
                print(cube)
    
    # Summary for multiple solves
    if args.count > 1:
        solve_rate = solved_count / args.count
        avg_moves = total_moves / max(solved_count, 1)
        print(f"\nResults for {args.count} scrambles of depth {args.scramble}:")
        print(f"  Solve rate: {solve_rate:.1%} ({solved_count}/{args.count})")
        if solved_count > 0:
            print(f"  Avg moves when solved: {avg_moves:.1f}")


if __name__ == "__main__":
    main()
