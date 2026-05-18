"""
Pure Python Rubik's Cube Implementation
Fallback when C++ module is not available.
Slower than C++ but works without a compiler.
"""

import random
from typing import List, Optional
import numpy as np


class Cube:
    """
    Rubik's Cube representation using sticker-based model.
    
    Face indices:
        0 = Up (White)
        1 = Down (Yellow)  
        2 = Front (Green)
        3 = Back (Blue)
        4 = Left (Orange)
        5 = Right (Red)
    
    Each face is a 3x3 grid stored as a flat list of 9 values.
    Total state: 54 sticker values (0-5 representing colors).
    """
    
    # Move names for display
    MOVE_NAMES = [
        "U", "U'", "D", "D'", "F", "F'", "B", "B'", 
        "L", "L'", "R", "R'", "M", "M'", "E", "E'", "S", "S'"
    ]
    
    def __init__(self):
        """Initialize a solved cube."""
        self.reset()
    
    def reset(self):
        """Reset cube to solved state."""
        # Each face has 9 stickers of the same color (face index)
        self.state = []
        for face in range(6):
            self.state.extend([face] * 9)
    
    def get_state(self) -> List[int]:
        """Return the current state as a list of 54 integers (0-5)."""
        return self.state.copy()
    
    def set_state(self, state: List[int]):
        """Set the cube state from a list of 54 integers."""
        if len(state) != 54:
            raise ValueError("State must have exactly 54 values")
        self.state = list(state)
    
    def is_solved(self) -> bool:
        """Check if the cube is in solved state."""
        for face in range(6):
            start = face * 9
            face_color = self.state[start]
            for i in range(9):
                if self.state[start + i] != face_color:
                    return False
        return True
    
    def _rotate_face_cw(self, face: int):
        """Rotate a face 90 degrees clockwise."""
        start = face * 9
        f = self.state[start:start + 9]
        # Clockwise rotation mapping
        self.state[start:start + 9] = [
            f[6], f[3], f[0],
            f[7], f[4], f[1],
            f[8], f[5], f[2]
        ]
    
    def _rotate_face_ccw(self, face: int):
        """Rotate a face 90 degrees counter-clockwise."""
        start = face * 9
        f = self.state[start:start + 9]
        # Counter-clockwise rotation mapping
        self.state[start:start + 9] = [
            f[2], f[5], f[8],
            f[1], f[4], f[7],
            f[0], f[3], f[6]
        ]
    
    def _get_face(self, face: int) -> List[int]:
        """Get the 9 stickers of a face."""
        start = face * 9
        return self.state[start:start + 9]
    
    def _set_face(self, face: int, values: List[int]):
        """Set the 9 stickers of a face."""
        start = face * 9
        self.state[start:start + 9] = values
    
    def apply_move(self, move_id: int):
        """
        Apply a move by ID (0-17).
        
        Moves:
            0=U, 1=U', 2=D, 3=D', 4=F, 5=F', 6=B, 7=B',
            8=L, 9=L', 10=R, 11=R', 12=M, 13=M', 14=E, 15=E', 16=S, 17=S'
        """
        if move_id < 0 or move_id > 17:
            raise ValueError(f"Invalid move_id: {move_id}. Must be 0-17.")
        
        # Face indices
        UP, DOWN, FRONT, BACK, LEFT, RIGHT = 0, 1, 2, 3, 4, 5
        
        if move_id == 0:  # U
            self._rotate_face_cw(UP)
            self._cycle_edges_u(clockwise=True)
        elif move_id == 1:  # U'
            self._rotate_face_ccw(UP)
            self._cycle_edges_u(clockwise=False)
        elif move_id == 2:  # D
            self._rotate_face_cw(DOWN)
            self._cycle_edges_d(clockwise=True)
        elif move_id == 3:  # D'
            self._rotate_face_ccw(DOWN)
            self._cycle_edges_d(clockwise=False)
        elif move_id == 4:  # F
            self._rotate_face_cw(FRONT)
            self._cycle_edges_f(clockwise=True)
        elif move_id == 5:  # F'
            self._rotate_face_ccw(FRONT)
            self._cycle_edges_f(clockwise=False)
        elif move_id == 6:  # B
            self._rotate_face_cw(BACK)
            self._cycle_edges_b(clockwise=True)
        elif move_id == 7:  # B'
            self._rotate_face_ccw(BACK)
            self._cycle_edges_b(clockwise=False)
        elif move_id == 8:  # L
            self._rotate_face_cw(LEFT)
            self._cycle_edges_l(clockwise=True)
        elif move_id == 9:  # L'
            self._rotate_face_ccw(LEFT)
            self._cycle_edges_l(clockwise=False)
        elif move_id == 10:  # R
            self._rotate_face_cw(RIGHT)
            self._cycle_edges_r(clockwise=True)
        elif move_id == 11:  # R'
            self._rotate_face_ccw(RIGHT)
            self._cycle_edges_r(clockwise=False)
        elif move_id == 12:  # M (follows L direction)
            self._cycle_edges_m(clockwise=True)
        elif move_id == 13:  # M'
            self._cycle_edges_m(clockwise=False)
        elif move_id == 14:  # E (follows D direction)
            self._cycle_edges_e(clockwise=True)
        elif move_id == 15:  # E'
            self._cycle_edges_e(clockwise=False)
        elif move_id == 16:  # S (follows F direction)
            self._cycle_edges_s(clockwise=True)
        elif move_id == 17:  # S'
            self._cycle_edges_s(clockwise=False)
    
    def _cycle_edges_u(self, clockwise: bool):
        """Cycle the edges adjacent to the U face."""
        # Indices: Front top row, Right top row, Back top row, Left top row
        # Front=2, Right=5, Back=3, Left=4
        f = self.state[2*9:2*9+3]   # Front top row [0,1,2]
        r = self.state[5*9:5*9+3]   # Right top row
        b = self.state[3*9:3*9+3]   # Back top row
        l = self.state[4*9:4*9+3]   # Left top row
        
        if clockwise:
            self.state[2*9:2*9+3] = r
            self.state[5*9:5*9+3] = b
            self.state[3*9:3*9+3] = l
            self.state[4*9:4*9+3] = f
        else:
            self.state[2*9:2*9+3] = l
            self.state[4*9:4*9+3] = b
            self.state[3*9:3*9+3] = r
            self.state[5*9:5*9+3] = f
    
    def _cycle_edges_d(self, clockwise: bool):
        """Cycle the edges adjacent to the D face."""
        # Bottom rows of Front, Left, Back, Right
        f = self.state[2*9+6:2*9+9]
        l = self.state[4*9+6:4*9+9]
        b = self.state[3*9+6:3*9+9]
        r = self.state[5*9+6:5*9+9]
        
        if clockwise:
            self.state[2*9+6:2*9+9] = l
            self.state[4*9+6:4*9+9] = b
            self.state[3*9+6:3*9+9] = r
            self.state[5*9+6:5*9+9] = f
        else:
            self.state[2*9+6:2*9+9] = r
            self.state[5*9+6:5*9+9] = b
            self.state[3*9+6:3*9+9] = l
            self.state[4*9+6:4*9+9] = f
    
    def _cycle_edges_f(self, clockwise: bool):
        """Cycle the edges adjacent to the F face."""
        # Up bottom row, Right left col, Down top row, Left right col
        u_row = [self.state[0*9+6], self.state[0*9+7], self.state[0*9+8]]
        r_col = [self.state[5*9+0], self.state[5*9+3], self.state[5*9+6]]
        d_row = [self.state[1*9+0], self.state[1*9+1], self.state[1*9+2]]
        l_col = [self.state[4*9+2], self.state[4*9+5], self.state[4*9+8]]
        
        if clockwise:
            # U bottom -> R left col
            self.state[5*9+0], self.state[5*9+3], self.state[5*9+6] = u_row[0], u_row[1], u_row[2]
            # R left col -> D top row (reversed)
            self.state[1*9+0], self.state[1*9+1], self.state[1*9+2] = r_col[2], r_col[1], r_col[0]
            # D top row -> L right col
            self.state[4*9+2], self.state[4*9+5], self.state[4*9+8] = d_row[0], d_row[1], d_row[2]
            # L right col -> U bottom row (reversed)
            self.state[0*9+6], self.state[0*9+7], self.state[0*9+8] = l_col[2], l_col[1], l_col[0]
        else:
            # U bottom -> L right col (reversed)
            self.state[4*9+2], self.state[4*9+5], self.state[4*9+8] = u_row[2], u_row[1], u_row[0]
            # L right col -> D top row
            self.state[1*9+0], self.state[1*9+1], self.state[1*9+2] = l_col[0], l_col[1], l_col[2]
            # D top row -> R left col (reversed)
            self.state[5*9+0], self.state[5*9+3], self.state[5*9+6] = d_row[2], d_row[1], d_row[0]
            # R left col -> U bottom row
            self.state[0*9+6], self.state[0*9+7], self.state[0*9+8] = r_col[0], r_col[1], r_col[2]
    
    def _cycle_edges_b(self, clockwise: bool):
        """Cycle the edges adjacent to the B face."""
        # Up top row, Left left col, Down bottom row, Right right col
        u_row = [self.state[0*9+0], self.state[0*9+1], self.state[0*9+2]]
        l_col = [self.state[4*9+0], self.state[4*9+3], self.state[4*9+6]]
        d_row = [self.state[1*9+6], self.state[1*9+7], self.state[1*9+8]]
        r_col = [self.state[5*9+2], self.state[5*9+5], self.state[5*9+8]]
        
        if clockwise:
            # U top -> L left col (reversed)
            self.state[4*9+0], self.state[4*9+3], self.state[4*9+6] = u_row[2], u_row[1], u_row[0]
            # L left col -> D bottom row
            self.state[1*9+6], self.state[1*9+7], self.state[1*9+8] = l_col[0], l_col[1], l_col[2]
            # D bottom row -> R right col (reversed)
            self.state[5*9+2], self.state[5*9+5], self.state[5*9+8] = d_row[2], d_row[1], d_row[0]
            # R right col -> U top row
            self.state[0*9+0], self.state[0*9+1], self.state[0*9+2] = r_col[0], r_col[1], r_col[2]
        else:
            # U top -> R right col (reversed)
            self.state[5*9+2], self.state[5*9+5], self.state[5*9+8] = u_row[2], u_row[1], u_row[0]
            # R right col -> D bottom row
            self.state[1*9+6], self.state[1*9+7], self.state[1*9+8] = r_col[0], r_col[1], r_col[2]
            # D bottom row -> L left col (reversed)
            self.state[4*9+0], self.state[4*9+3], self.state[4*9+6] = d_row[2], d_row[1], d_row[0]
            # L left col -> U top row
            self.state[0*9+0], self.state[0*9+1], self.state[0*9+2] = l_col[0], l_col[1], l_col[2]
    
    def _cycle_edges_l(self, clockwise: bool):
        """Cycle the edges adjacent to the L face."""
        # Up left col, Front left col, Down left col, Back right col
        u_col = [self.state[0*9+0], self.state[0*9+3], self.state[0*9+6]]
        f_col = [self.state[2*9+0], self.state[2*9+3], self.state[2*9+6]]
        d_col = [self.state[1*9+0], self.state[1*9+3], self.state[1*9+6]]
        b_col = [self.state[3*9+2], self.state[3*9+5], self.state[3*9+8]]  # Right col of back
        
        if clockwise:
            # U left col -> F left col
            self.state[2*9+0], self.state[2*9+3], self.state[2*9+6] = u_col[0], u_col[1], u_col[2]
            # F left col -> D left col
            self.state[1*9+0], self.state[1*9+3], self.state[1*9+6] = f_col[0], f_col[1], f_col[2]
            # D left col -> B right col (reversed)
            self.state[3*9+2], self.state[3*9+5], self.state[3*9+8] = d_col[2], d_col[1], d_col[0]
            # B right col -> U left col (reversed)
            self.state[0*9+0], self.state[0*9+3], self.state[0*9+6] = b_col[2], b_col[1], b_col[0]
        else:
            # U left col -> B right col (reversed)
            self.state[3*9+2], self.state[3*9+5], self.state[3*9+8] = u_col[2], u_col[1], u_col[0]
            # B right col -> D left col (reversed)
            self.state[1*9+0], self.state[1*9+3], self.state[1*9+6] = b_col[2], b_col[1], b_col[0]
            # D left col -> F left col
            self.state[2*9+0], self.state[2*9+3], self.state[2*9+6] = d_col[0], d_col[1], d_col[2]
            # F left col -> U left col
            self.state[0*9+0], self.state[0*9+3], self.state[0*9+6] = f_col[0], f_col[1], f_col[2]
    
    def _cycle_edges_r(self, clockwise: bool):
        """Cycle the edges adjacent to the R face."""
        # Up right col, Back left col, Down right col, Front right col
        u_col = [self.state[0*9+2], self.state[0*9+5], self.state[0*9+8]]
        b_col = [self.state[3*9+0], self.state[3*9+3], self.state[3*9+6]]  # Left col of back
        d_col = [self.state[1*9+2], self.state[1*9+5], self.state[1*9+8]]
        f_col = [self.state[2*9+2], self.state[2*9+5], self.state[2*9+8]]
        
        if clockwise:
            # U right col -> B left col (reversed)
            self.state[3*9+0], self.state[3*9+3], self.state[3*9+6] = u_col[2], u_col[1], u_col[0]
            # B left col -> D right col (reversed)
            self.state[1*9+2], self.state[1*9+5], self.state[1*9+8] = b_col[2], b_col[1], b_col[0]
            # D right col -> F right col
            self.state[2*9+2], self.state[2*9+5], self.state[2*9+8] = d_col[0], d_col[1], d_col[2]
            # F right col -> U right col
            self.state[0*9+2], self.state[0*9+5], self.state[0*9+8] = f_col[0], f_col[1], f_col[2]
        else:
            # U right col -> F right col
            self.state[2*9+2], self.state[2*9+5], self.state[2*9+8] = u_col[0], u_col[1], u_col[2]
            # F right col -> D right col
            self.state[1*9+2], self.state[1*9+5], self.state[1*9+8] = f_col[0], f_col[1], f_col[2]
            # D right col -> B left col (reversed)
            self.state[3*9+0], self.state[3*9+3], self.state[3*9+6] = d_col[2], d_col[1], d_col[0]
            # B left col -> U right col (reversed)
            self.state[0*9+2], self.state[0*9+5], self.state[0*9+8] = b_col[2], b_col[1], b_col[0]
    
    def _cycle_edges_m(self, clockwise: bool):
        """M slice - middle layer following L direction."""
        # Middle columns: Up, Front, Down, Back
        u_col = [self.state[0*9+1], self.state[0*9+4], self.state[0*9+7]]
        f_col = [self.state[2*9+1], self.state[2*9+4], self.state[2*9+7]]
        d_col = [self.state[1*9+1], self.state[1*9+4], self.state[1*9+7]]
        b_col = [self.state[3*9+1], self.state[3*9+4], self.state[3*9+7]]
        
        if clockwise:  # M follows L direction
            # U -> F
            self.state[2*9+1], self.state[2*9+4], self.state[2*9+7] = u_col[0], u_col[1], u_col[2]
            # F -> D
            self.state[1*9+1], self.state[1*9+4], self.state[1*9+7] = f_col[0], f_col[1], f_col[2]
            # D -> B (reversed)
            self.state[3*9+1], self.state[3*9+4], self.state[3*9+7] = d_col[2], d_col[1], d_col[0]
            # B -> U (reversed)
            self.state[0*9+1], self.state[0*9+4], self.state[0*9+7] = b_col[2], b_col[1], b_col[0]
        else:
            # U -> B (reversed)
            self.state[3*9+1], self.state[3*9+4], self.state[3*9+7] = u_col[2], u_col[1], u_col[0]
            # B -> D (reversed)
            self.state[1*9+1], self.state[1*9+4], self.state[1*9+7] = b_col[2], b_col[1], b_col[0]
            # D -> F
            self.state[2*9+1], self.state[2*9+4], self.state[2*9+7] = d_col[0], d_col[1], d_col[2]
            # F -> U
            self.state[0*9+1], self.state[0*9+4], self.state[0*9+7] = f_col[0], f_col[1], f_col[2]
    
    def _cycle_edges_e(self, clockwise: bool):
        """E slice - middle layer following D direction."""
        # Middle rows: Front, Left, Back, Right
        f_row = [self.state[2*9+3], self.state[2*9+4], self.state[2*9+5]]
        l_row = [self.state[4*9+3], self.state[4*9+4], self.state[4*9+5]]
        b_row = [self.state[3*9+3], self.state[3*9+4], self.state[3*9+5]]
        r_row = [self.state[5*9+3], self.state[5*9+4], self.state[5*9+5]]
        
        if clockwise:  # E follows D direction
            # F -> L
            self.state[4*9+3], self.state[4*9+4], self.state[4*9+5] = f_row[0], f_row[1], f_row[2]
            # L -> B
            self.state[3*9+3], self.state[3*9+4], self.state[3*9+5] = l_row[0], l_row[1], l_row[2]
            # B -> R
            self.state[5*9+3], self.state[5*9+4], self.state[5*9+5] = b_row[0], b_row[1], b_row[2]
            # R -> F
            self.state[2*9+3], self.state[2*9+4], self.state[2*9+5] = r_row[0], r_row[1], r_row[2]
        else:
            # F -> R
            self.state[5*9+3], self.state[5*9+4], self.state[5*9+5] = f_row[0], f_row[1], f_row[2]
            # R -> B
            self.state[3*9+3], self.state[3*9+4], self.state[3*9+5] = r_row[0], r_row[1], r_row[2]
            # B -> L
            self.state[4*9+3], self.state[4*9+4], self.state[4*9+5] = b_row[0], b_row[1], b_row[2]
            # L -> F
            self.state[2*9+3], self.state[2*9+4], self.state[2*9+5] = l_row[0], l_row[1], l_row[2]
    
    def _cycle_edges_s(self, clockwise: bool):
        """S slice - middle layer following F direction."""
        # Middle slices: Up middle row, Right middle col, Down middle row, Left middle col
        u_row = [self.state[0*9+3], self.state[0*9+4], self.state[0*9+5]]
        r_col = [self.state[5*9+1], self.state[5*9+4], self.state[5*9+7]]
        d_row = [self.state[1*9+3], self.state[1*9+4], self.state[1*9+5]]
        l_col = [self.state[4*9+1], self.state[4*9+4], self.state[4*9+7]]
        
        if clockwise:  # S follows F direction
            # U middle row -> R middle col
            self.state[5*9+1], self.state[5*9+4], self.state[5*9+7] = u_row[0], u_row[1], u_row[2]
            # R middle col -> D middle row (reversed)
            self.state[1*9+3], self.state[1*9+4], self.state[1*9+5] = r_col[2], r_col[1], r_col[0]
            # D middle row -> L middle col
            self.state[4*9+1], self.state[4*9+4], self.state[4*9+7] = d_row[0], d_row[1], d_row[2]
            # L middle col -> U middle row (reversed)
            self.state[0*9+3], self.state[0*9+4], self.state[0*9+5] = l_col[2], l_col[1], l_col[0]
        else:
            # U middle row -> L middle col (reversed)
            self.state[4*9+1], self.state[4*9+4], self.state[4*9+7] = u_row[2], u_row[1], u_row[0]
            # L middle col -> D middle row
            self.state[1*9+3], self.state[1*9+4], self.state[1*9+5] = l_col[0], l_col[1], l_col[2]
            # D middle row -> R middle col (reversed)
            self.state[5*9+1], self.state[5*9+4], self.state[5*9+7] = d_row[2], d_row[1], d_row[0]
            # R middle col -> U middle row
            self.state[0*9+3], self.state[0*9+4], self.state[0*9+5] = r_col[0], r_col[1], r_col[2]
    
    def scramble(self, n_moves: int, seed: Optional[int] = None) -> List[int]:
        """
        Scramble the cube with n random moves.
        Returns the list of moves applied.
        """
        if seed is not None:
            random.seed(seed)
        
        moves = []
        last_move = -1
        
        for _ in range(n_moves):
            # Avoid undoing the previous move
            move = random.randint(0, 17)
            while move == last_move ^ 1:  # Avoid inverse move
                move = random.randint(0, 17)
            
            self.apply_move(move)
            moves.append(move)
            last_move = move
        
        return moves
    
    def copy(self) -> 'Cube':
        """Create a deep copy of this cube."""
        new_cube = Cube()
        new_cube.state = self.state.copy()
        return new_cube
    
    def to_string(self) -> str:
        """Return a string visualization of the cube."""
        colors = ['W', 'Y', 'G', 'B', 'O', 'R']  # Color codes
        
        def face_str(face_idx: int) -> List[List[str]]:
            start = face_idx * 9
            return [
                [colors[self.state[start + i]] for i in range(3)],
                [colors[self.state[start + i]] for i in range(3, 6)],
                [colors[self.state[start + i]] for i in range(6, 9)]
            ]
        
        up = face_str(0)
        down = face_str(1)
        front = face_str(2)
        back = face_str(3)
        left = face_str(4)
        right = face_str(5)
        
        lines = []
        # Up face
        for row in up:
            lines.append("      " + " ".join(row))
        lines.append("")
        # Middle band: Left, Front, Right, Back
        for i in range(3):
            lines.append(f"{' '.join(left[i])}  {' '.join(front[i])}  {' '.join(right[i])}  {' '.join(back[i])}")
        lines.append("")
        # Down face
        for row in down:
            lines.append("      " + " ".join(row))
        
        return "\n".join(lines)
    
    @staticmethod
    def get_move_name(move_id: int) -> str:
        """Get the standard notation for a move."""
        return Cube.MOVE_NAMES[move_id]
    
    @staticmethod
    def get_inverse_move(move_id: int) -> int:
        """Get the inverse of a move (e.g., U -> U')."""
        return move_id ^ 1  # XOR with 1 flips between clockwise and counter-clockwise


# Convenience function for creating NumPy array state
def state_to_numpy(cube: Cube) -> np.ndarray:
    """Convert cube state to numpy array of shape (6, 3, 3)."""
    state = cube.get_state()
    return np.array(state).reshape(6, 3, 3)


def numpy_to_state(arr: np.ndarray) -> List[int]:
    """Convert numpy array back to flat state list."""
    return arr.flatten().tolist()
