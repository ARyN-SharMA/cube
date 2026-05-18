#pragma once

#include <array>
#include <vector>
#include <string>
#include <random>

/**
 * Rubik's Cube Simulation
 * 
 * Face layout (indices 0-5):
 *   0 = Up (White)
 *   1 = Down (Yellow)
 *   2 = Front (Green)
 *   3 = Back (Blue)
 *   4 = Left (Orange)
 *   5 = Right (Red)
 * 
 * Each face has 9 stickers (3x3):
 *   0 1 2
 *   3 4 5
 *   6 7 8
 * 
 * Total: 54 stickers stored as a flat array
 */

class Cube {
public:
    // 54 stickers: 6 faces × 9 stickers each
    // Value 0-5 represents color (same as solved face index)
    std::array<int, 54> stickers;
    
    // Random number generator for scrambling
    std::mt19937 rng;
    
    Cube();
    
    // Reset to solved state
    void reset();
    
    // Apply a move by ID (0-17)
    // 0-11: Face moves (U, U', D, D', F, F', B, B', L, L', R, R')
    // 12-17: Slice moves (M, M', E, E', S, S')
    void apply_move(int move_id);
    
    // Get state as vector (for Python binding)
    std::vector<int> get_state() const;
    
    // Set state from vector (for beam search)
    void set_state(const std::vector<int>& state);
    
    // Check if solved
    bool is_solved() const;
    
    // Random scramble with n moves
    void scramble(int n_moves);
    
    // Debug visualization
    std::string to_string() const;
    
    // Move name lookup
    static std::string move_name(int move_id);
    
private:
    // Face rotations (clockwise and counter-clockwise)
    void rotate_face_cw(int face);
    void rotate_face_ccw(int face);
    
    // Individual moves
    void move_U();   void move_U_prime();
    void move_D();   void move_D_prime();
    void move_F();   void move_F_prime();
    void move_B();   void move_B_prime();
    void move_L();   void move_L_prime();
    void move_R();   void move_R_prime();
    
    // Slice moves
    void move_M();   void move_M_prime();  // Middle (between L and R, follows L)
    void move_E();   void move_E_prime();  // Equatorial (between U and D, follows D)
    void move_S();   void move_S_prime();  // Standing (between F and B, follows F)
    
    // Helper: cycle 4 stickers
    void cycle4(int a, int b, int c, int d);
};
