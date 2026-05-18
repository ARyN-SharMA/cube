#include "cube.hpp"
#include <sstream>
#include <algorithm>

// Color names for visualization
static const char* COLOR_NAMES[] = {"W", "Y", "G", "B", "O", "R"};
static const char* MOVE_NAMES[] = {
    "U", "U'", "D", "D'", "F", "F'", "B", "B'", "L", "L'", "R", "R'",
    "M", "M'", "E", "E'", "S", "S'"
};

Cube::Cube() : rng(std::random_device{}()) {
    reset();
}

void Cube::reset() {
    // Each face starts with its own color (0-5)
    for (int face = 0; face < 6; face++) {
        for (int i = 0; i < 9; i++) {
            stickers[face * 9 + i] = face;
        }
    }
}

std::vector<int> Cube::get_state() const {
    return std::vector<int>(stickers.begin(), stickers.end());
}

void Cube::set_state(const std::vector<int>& state) {
    if (state.size() == 54) {
        std::copy(state.begin(), state.end(), stickers.begin());
    }
}

bool Cube::is_solved() const {
    for (int face = 0; face < 6; face++) {
        int expected_color = stickers[face * 9 + 4];  // Center determines face color
        for (int i = 0; i < 9; i++) {
            if (stickers[face * 9 + i] != expected_color) {
                return false;
            }
        }
    }
    return true;
}

void Cube::scramble(int n_moves) {
    std::uniform_int_distribution<int> dist(0, 17);
    int last_move = -1;
    
    for (int i = 0; i < n_moves; i++) {
        int move;
        do {
            move = dist(rng);
        } while (move == last_move || (move ^ 1) == last_move);  // Avoid redundant moves
        
        apply_move(move);
        last_move = move;
    }
}

std::string Cube::to_string() const {
    std::stringstream ss;
    
    // Print Up face
    ss << "      ";
    for (int i = 0; i < 3; i++) ss << COLOR_NAMES[stickers[0*9 + i]] << " ";
    ss << "\n      ";
    for (int i = 3; i < 6; i++) ss << COLOR_NAMES[stickers[0*9 + i]] << " ";
    ss << "\n      ";
    for (int i = 6; i < 9; i++) ss << COLOR_NAMES[stickers[0*9 + i]] << " ";
    ss << "\n";
    
    // Print Left, Front, Right, Back (middle row)
    for (int row = 0; row < 3; row++) {
        // Left
        for (int i = 0; i < 3; i++) ss << COLOR_NAMES[stickers[4*9 + row*3 + i]] << " ";
        // Front
        for (int i = 0; i < 3; i++) ss << COLOR_NAMES[stickers[2*9 + row*3 + i]] << " ";
        // Right
        for (int i = 0; i < 3; i++) ss << COLOR_NAMES[stickers[5*9 + row*3 + i]] << " ";
        // Back
        for (int i = 0; i < 3; i++) ss << COLOR_NAMES[stickers[3*9 + row*3 + i]] << " ";
        ss << "\n";
    }
    
    // Print Down face
    ss << "      ";
    for (int i = 0; i < 3; i++) ss << COLOR_NAMES[stickers[1*9 + i]] << " ";
    ss << "\n      ";
    for (int i = 3; i < 6; i++) ss << COLOR_NAMES[stickers[1*9 + i]] << " ";
    ss << "\n      ";
    for (int i = 6; i < 9; i++) ss << COLOR_NAMES[stickers[1*9 + i]] << " ";
    ss << "\n";
    
    return ss.str();
}

std::string Cube::move_name(int move_id) {
    if (move_id >= 0 && move_id < 18) {
        return MOVE_NAMES[move_id];
    }
    return "?";
}

// Helper: Cycle 4 stickers clockwise: a <- b <- c <- d <- a
void Cube::cycle4(int a, int b, int c, int d) {
    int temp = stickers[a];
    stickers[a] = stickers[d];
    stickers[d] = stickers[c];
    stickers[c] = stickers[b];
    stickers[b] = temp;
}

// Rotate a face 90° clockwise
void Cube::rotate_face_cw(int face) {
    int f = face * 9;
    // Corners: 0->2->8->6->0
    cycle4(f+0, f+6, f+8, f+2);
    // Edges: 1->3->7->5->1
    cycle4(f+1, f+3, f+7, f+5);
}

// Rotate a face 90° counter-clockwise
void Cube::rotate_face_ccw(int face) {
    int f = face * 9;
    // Corners: 0->6->8->2->0 (reverse of CW)
    cycle4(f+0, f+2, f+8, f+6);
    // Edges: 1->5->7->3->1
    cycle4(f+1, f+5, f+7, f+3);
}

void Cube::apply_move(int move_id) {
    switch (move_id) {
        case 0:  move_U(); break;
        case 1:  move_U_prime(); break;
        case 2:  move_D(); break;
        case 3:  move_D_prime(); break;
        case 4:  move_F(); break;
        case 5:  move_F_prime(); break;
        case 6:  move_B(); break;
        case 7:  move_B_prime(); break;
        case 8:  move_L(); break;
        case 9:  move_L_prime(); break;
        case 10: move_R(); break;
        case 11: move_R_prime(); break;
        case 12: move_M(); break;
        case 13: move_M_prime(); break;
        case 14: move_E(); break;
        case 15: move_E_prime(); break;
        case 16: move_S(); break;
        case 17: move_S_prime(); break;
    }
}

// ========== Face Moves ==========

// U (Up clockwise)
void Cube::move_U() {
    rotate_face_cw(0);  // Rotate Up face
    // Cycle top rows: Front -> Left -> Back -> Right -> Front
    int temp[3] = {stickers[2*9+0], stickers[2*9+1], stickers[2*9+2]};
    // Front <- Right
    stickers[2*9+0] = stickers[5*9+0];
    stickers[2*9+1] = stickers[5*9+1];
    stickers[2*9+2] = stickers[5*9+2];
    // Right <- Back
    stickers[5*9+0] = stickers[3*9+0];
    stickers[5*9+1] = stickers[3*9+1];
    stickers[5*9+2] = stickers[3*9+2];
    // Back <- Left
    stickers[3*9+0] = stickers[4*9+0];
    stickers[3*9+1] = stickers[4*9+1];
    stickers[3*9+2] = stickers[4*9+2];
    // Left <- Front (temp)
    stickers[4*9+0] = temp[0];
    stickers[4*9+1] = temp[1];
    stickers[4*9+2] = temp[2];
}

void Cube::move_U_prime() {
    rotate_face_ccw(0);
    int temp[3] = {stickers[2*9+0], stickers[2*9+1], stickers[2*9+2]};
    // Front <- Left
    stickers[2*9+0] = stickers[4*9+0];
    stickers[2*9+1] = stickers[4*9+1];
    stickers[2*9+2] = stickers[4*9+2];
    // Left <- Back
    stickers[4*9+0] = stickers[3*9+0];
    stickers[4*9+1] = stickers[3*9+1];
    stickers[4*9+2] = stickers[3*9+2];
    // Back <- Right
    stickers[3*9+0] = stickers[5*9+0];
    stickers[3*9+1] = stickers[5*9+1];
    stickers[3*9+2] = stickers[5*9+2];
    // Right <- Front (temp)
    stickers[5*9+0] = temp[0];
    stickers[5*9+1] = temp[1];
    stickers[5*9+2] = temp[2];
}

// D (Down clockwise - when looking from bottom)
void Cube::move_D() {
    rotate_face_cw(1);
    int temp[3] = {stickers[2*9+6], stickers[2*9+7], stickers[2*9+8]};
    // Front <- Left
    stickers[2*9+6] = stickers[4*9+6];
    stickers[2*9+7] = stickers[4*9+7];
    stickers[2*9+8] = stickers[4*9+8];
    // Left <- Back
    stickers[4*9+6] = stickers[3*9+6];
    stickers[4*9+7] = stickers[3*9+7];
    stickers[4*9+8] = stickers[3*9+8];
    // Back <- Right
    stickers[3*9+6] = stickers[5*9+6];
    stickers[3*9+7] = stickers[5*9+7];
    stickers[3*9+8] = stickers[5*9+8];
    // Right <- Front (temp)
    stickers[5*9+6] = temp[0];
    stickers[5*9+7] = temp[1];
    stickers[5*9+8] = temp[2];
}

void Cube::move_D_prime() {
    rotate_face_ccw(1);
    int temp[3] = {stickers[2*9+6], stickers[2*9+7], stickers[2*9+8]};
    // Front <- Right
    stickers[2*9+6] = stickers[5*9+6];
    stickers[2*9+7] = stickers[5*9+7];
    stickers[2*9+8] = stickers[5*9+8];
    // Right <- Back
    stickers[5*9+6] = stickers[3*9+6];
    stickers[5*9+7] = stickers[3*9+7];
    stickers[5*9+8] = stickers[3*9+8];
    // Back <- Left
    stickers[3*9+6] = stickers[4*9+6];
    stickers[3*9+7] = stickers[4*9+7];
    stickers[3*9+8] = stickers[4*9+8];
    // Left <- Front (temp)
    stickers[4*9+6] = temp[0];
    stickers[4*9+7] = temp[1];
    stickers[4*9+8] = temp[2];
}

// F (Front clockwise)
void Cube::move_F() {
    rotate_face_cw(2);
    // Cycle: Up-bottom -> Right-left -> Down-top -> Left-right
    int temp[3] = {stickers[0*9+6], stickers[0*9+7], stickers[0*9+8]};
    // Up-bottom <- Left-right-col (6,3,0)
    stickers[0*9+6] = stickers[4*9+8];
    stickers[0*9+7] = stickers[4*9+5];
    stickers[0*9+8] = stickers[4*9+2];
    // Left-right-col <- Down-top (reversed)
    stickers[4*9+2] = stickers[1*9+0];
    stickers[4*9+5] = stickers[1*9+1];
    stickers[4*9+8] = stickers[1*9+2];
    // Down-top <- Right-left-col (0,3,6)
    stickers[1*9+0] = stickers[5*9+6];
    stickers[1*9+1] = stickers[5*9+3];
    stickers[1*9+2] = stickers[5*9+0];
    // Right-left-col <- Up-bottom (temp)
    stickers[5*9+0] = temp[0];
    stickers[5*9+3] = temp[1];
    stickers[5*9+6] = temp[2];
}

void Cube::move_F_prime() {
    rotate_face_ccw(2);
    int temp[3] = {stickers[0*9+6], stickers[0*9+7], stickers[0*9+8]};
    // Up-bottom <- Right-left-col
    stickers[0*9+6] = stickers[5*9+0];
    stickers[0*9+7] = stickers[5*9+3];
    stickers[0*9+8] = stickers[5*9+6];
    // Right-left-col <- Down-top (reversed)
    stickers[5*9+0] = stickers[1*9+2];
    stickers[5*9+3] = stickers[1*9+1];
    stickers[5*9+6] = stickers[1*9+0];
    // Down-top <- Left-right-col
    stickers[1*9+0] = stickers[4*9+2];
    stickers[1*9+1] = stickers[4*9+5];
    stickers[1*9+2] = stickers[4*9+8];
    // Left-right-col <- Up-bottom (temp, reversed)
    stickers[4*9+2] = temp[2];
    stickers[4*9+5] = temp[1];
    stickers[4*9+8] = temp[0];
}

// B (Back clockwise - when looking from back)
void Cube::move_B() {
    rotate_face_cw(3);
    int temp[3] = {stickers[0*9+0], stickers[0*9+1], stickers[0*9+2]};
    // Up-top <- Right-right-col
    stickers[0*9+0] = stickers[5*9+2];
    stickers[0*9+1] = stickers[5*9+5];
    stickers[0*9+2] = stickers[5*9+8];
    // Right-right-col <- Down-bottom (reversed)
    stickers[5*9+2] = stickers[1*9+8];
    stickers[5*9+5] = stickers[1*9+7];
    stickers[5*9+8] = stickers[1*9+6];
    // Down-bottom <- Left-left-col
    stickers[1*9+6] = stickers[4*9+0];
    stickers[1*9+7] = stickers[4*9+3];
    stickers[1*9+8] = stickers[4*9+6];
    // Left-left-col <- Up-top (temp, reversed)
    stickers[4*9+0] = temp[2];
    stickers[4*9+3] = temp[1];
    stickers[4*9+6] = temp[0];
}

void Cube::move_B_prime() {
    rotate_face_ccw(3);
    int temp[3] = {stickers[0*9+0], stickers[0*9+1], stickers[0*9+2]};
    // Up-top <- Left-left-col (reversed)
    stickers[0*9+0] = stickers[4*9+6];
    stickers[0*9+1] = stickers[4*9+3];
    stickers[0*9+2] = stickers[4*9+0];
    // Left-left-col <- Down-bottom
    stickers[4*9+0] = stickers[1*9+6];
    stickers[4*9+3] = stickers[1*9+7];
    stickers[4*9+6] = stickers[1*9+8];
    // Down-bottom <- Right-right-col (reversed)
    stickers[1*9+6] = stickers[5*9+8];
    stickers[1*9+7] = stickers[5*9+5];
    stickers[1*9+8] = stickers[5*9+2];
    // Right-right-col <- Up-top (temp)
    stickers[5*9+2] = temp[0];
    stickers[5*9+5] = temp[1];
    stickers[5*9+8] = temp[2];
}

// L (Left clockwise - when looking from left)
void Cube::move_L() {
    rotate_face_cw(4);
    int temp[3] = {stickers[0*9+0], stickers[0*9+3], stickers[0*9+6]};
    // Up-left-col <- Back-right-col (reversed)
    stickers[0*9+0] = stickers[3*9+8];
    stickers[0*9+3] = stickers[3*9+5];
    stickers[0*9+6] = stickers[3*9+2];
    // Back-right-col <- Down-left-col (reversed)
    stickers[3*9+2] = stickers[1*9+6];
    stickers[3*9+5] = stickers[1*9+3];
    stickers[3*9+8] = stickers[1*9+0];
    // Down-left-col <- Front-left-col
    stickers[1*9+0] = stickers[2*9+0];
    stickers[1*9+3] = stickers[2*9+3];
    stickers[1*9+6] = stickers[2*9+6];
    // Front-left-col <- Up-left-col (temp)
    stickers[2*9+0] = temp[0];
    stickers[2*9+3] = temp[1];
    stickers[2*9+6] = temp[2];
}

void Cube::move_L_prime() {
    rotate_face_ccw(4);
    int temp[3] = {stickers[0*9+0], stickers[0*9+3], stickers[0*9+6]};
    // Up-left-col <- Front-left-col
    stickers[0*9+0] = stickers[2*9+0];
    stickers[0*9+3] = stickers[2*9+3];
    stickers[0*9+6] = stickers[2*9+6];
    // Front-left-col <- Down-left-col
    stickers[2*9+0] = stickers[1*9+0];
    stickers[2*9+3] = stickers[1*9+3];
    stickers[2*9+6] = stickers[1*9+6];
    // Down-left-col <- Back-right-col (reversed)
    stickers[1*9+0] = stickers[3*9+8];
    stickers[1*9+3] = stickers[3*9+5];
    stickers[1*9+6] = stickers[3*9+2];
    // Back-right-col <- Up-left-col (temp, reversed)
    stickers[3*9+2] = temp[2];
    stickers[3*9+5] = temp[1];
    stickers[3*9+8] = temp[0];
}

// R (Right clockwise - when looking from right)
void Cube::move_R() {
    rotate_face_cw(5);
    int temp[3] = {stickers[0*9+2], stickers[0*9+5], stickers[0*9+8]};
    // Up-right-col <- Front-right-col
    stickers[0*9+2] = stickers[2*9+2];
    stickers[0*9+5] = stickers[2*9+5];
    stickers[0*9+8] = stickers[2*9+8];
    // Front-right-col <- Down-right-col
    stickers[2*9+2] = stickers[1*9+2];
    stickers[2*9+5] = stickers[1*9+5];
    stickers[2*9+8] = stickers[1*9+8];
    // Down-right-col <- Back-left-col (reversed)
    stickers[1*9+2] = stickers[3*9+6];
    stickers[1*9+5] = stickers[3*9+3];
    stickers[1*9+8] = stickers[3*9+0];
    // Back-left-col <- Up-right-col (temp, reversed)
    stickers[3*9+0] = temp[2];
    stickers[3*9+3] = temp[1];
    stickers[3*9+6] = temp[0];
}

void Cube::move_R_prime() {
    rotate_face_ccw(5);
    int temp[3] = {stickers[0*9+2], stickers[0*9+5], stickers[0*9+8]};
    // Up-right-col <- Back-left-col (reversed)
    stickers[0*9+2] = stickers[3*9+6];
    stickers[0*9+5] = stickers[3*9+3];
    stickers[0*9+8] = stickers[3*9+0];
    // Back-left-col <- Down-right-col (reversed)
    stickers[3*9+0] = stickers[1*9+8];
    stickers[3*9+3] = stickers[1*9+5];
    stickers[3*9+6] = stickers[1*9+2];
    // Down-right-col <- Front-right-col
    stickers[1*9+2] = stickers[2*9+2];
    stickers[1*9+5] = stickers[2*9+5];
    stickers[1*9+8] = stickers[2*9+8];
    // Front-right-col <- Up-right-col (temp)
    stickers[2*9+2] = temp[0];
    stickers[2*9+5] = temp[1];
    stickers[2*9+8] = temp[2];
}

// ========== Slice Moves ==========

// M (Middle slice - follows L direction, between L and R)
void Cube::move_M() {
    int temp[3] = {stickers[0*9+1], stickers[0*9+4], stickers[0*9+7]};
    // Up-middle-col <- Back-middle-col (reversed)
    stickers[0*9+1] = stickers[3*9+7];
    stickers[0*9+4] = stickers[3*9+4];
    stickers[0*9+7] = stickers[3*9+1];
    // Back-middle-col <- Down-middle-col (reversed)
    stickers[3*9+1] = stickers[1*9+7];
    stickers[3*9+4] = stickers[1*9+4];
    stickers[3*9+7] = stickers[1*9+1];
    // Down-middle-col <- Front-middle-col
    stickers[1*9+1] = stickers[2*9+1];
    stickers[1*9+4] = stickers[2*9+4];
    stickers[1*9+7] = stickers[2*9+7];
    // Front-middle-col <- Up-middle-col (temp)
    stickers[2*9+1] = temp[0];
    stickers[2*9+4] = temp[1];
    stickers[2*9+7] = temp[2];
}

void Cube::move_M_prime() {
    int temp[3] = {stickers[0*9+1], stickers[0*9+4], stickers[0*9+7]};
    // Up-middle-col <- Front-middle-col
    stickers[0*9+1] = stickers[2*9+1];
    stickers[0*9+4] = stickers[2*9+4];
    stickers[0*9+7] = stickers[2*9+7];
    // Front-middle-col <- Down-middle-col
    stickers[2*9+1] = stickers[1*9+1];
    stickers[2*9+4] = stickers[1*9+4];
    stickers[2*9+7] = stickers[1*9+7];
    // Down-middle-col <- Back-middle-col (reversed)
    stickers[1*9+1] = stickers[3*9+7];
    stickers[1*9+4] = stickers[3*9+4];
    stickers[1*9+7] = stickers[3*9+1];
    // Back-middle-col <- Up-middle-col (temp, reversed)
    stickers[3*9+1] = temp[2];
    stickers[3*9+4] = temp[1];
    stickers[3*9+7] = temp[0];
}

// E (Equatorial slice - follows D direction, between U and D)
void Cube::move_E() {
    int temp[3] = {stickers[2*9+3], stickers[2*9+4], stickers[2*9+5]};
    // Front-middle-row <- Left-middle-row
    stickers[2*9+3] = stickers[4*9+3];
    stickers[2*9+4] = stickers[4*9+4];
    stickers[2*9+5] = stickers[4*9+5];
    // Left-middle-row <- Back-middle-row
    stickers[4*9+3] = stickers[3*9+3];
    stickers[4*9+4] = stickers[3*9+4];
    stickers[4*9+5] = stickers[3*9+5];
    // Back-middle-row <- Right-middle-row
    stickers[3*9+3] = stickers[5*9+3];
    stickers[3*9+4] = stickers[5*9+4];
    stickers[3*9+5] = stickers[5*9+5];
    // Right-middle-row <- Front-middle-row (temp)
    stickers[5*9+3] = temp[0];
    stickers[5*9+4] = temp[1];
    stickers[5*9+5] = temp[2];
}

void Cube::move_E_prime() {
    int temp[3] = {stickers[2*9+3], stickers[2*9+4], stickers[2*9+5]};
    // Front-middle-row <- Right-middle-row
    stickers[2*9+3] = stickers[5*9+3];
    stickers[2*9+4] = stickers[5*9+4];
    stickers[2*9+5] = stickers[5*9+5];
    // Right-middle-row <- Back-middle-row
    stickers[5*9+3] = stickers[3*9+3];
    stickers[5*9+4] = stickers[3*9+4];
    stickers[5*9+5] = stickers[3*9+5];
    // Back-middle-row <- Left-middle-row
    stickers[3*9+3] = stickers[4*9+3];
    stickers[3*9+4] = stickers[4*9+4];
    stickers[3*9+5] = stickers[4*9+5];
    // Left-middle-row <- Front-middle-row (temp)
    stickers[4*9+3] = temp[0];
    stickers[4*9+4] = temp[1];
    stickers[4*9+5] = temp[2];
}

// S (Standing slice - follows F direction, between F and B)
void Cube::move_S() {
    int temp[3] = {stickers[0*9+3], stickers[0*9+4], stickers[0*9+5]};
    // Up-middle-row <- Left-middle-col (6,3,0 -> positions 3,4,5)
    stickers[0*9+3] = stickers[4*9+7];
    stickers[0*9+4] = stickers[4*9+4];
    stickers[0*9+5] = stickers[4*9+1];
    // Left-middle-col <- Down-middle-row
    stickers[4*9+1] = stickers[1*9+3];
    stickers[4*9+4] = stickers[1*9+4];
    stickers[4*9+7] = stickers[1*9+5];
    // Down-middle-row <- Right-middle-col (reversed)
    stickers[1*9+3] = stickers[5*9+7];
    stickers[1*9+4] = stickers[5*9+4];
    stickers[1*9+5] = stickers[5*9+1];
    // Right-middle-col <- Up-middle-row (temp)
    stickers[5*9+1] = temp[0];
    stickers[5*9+4] = temp[1];
    stickers[5*9+7] = temp[2];
}

void Cube::move_S_prime() {
    int temp[3] = {stickers[0*9+3], stickers[0*9+4], stickers[0*9+5]};
    // Up-middle-row <- Right-middle-col
    stickers[0*9+3] = stickers[5*9+1];
    stickers[0*9+4] = stickers[5*9+4];
    stickers[0*9+5] = stickers[5*9+7];
    // Right-middle-col <- Down-middle-row (reversed)
    stickers[5*9+1] = stickers[1*9+5];
    stickers[5*9+4] = stickers[1*9+4];
    stickers[5*9+7] = stickers[1*9+3];
    // Down-middle-row <- Left-middle-col
    stickers[1*9+3] = stickers[4*9+1];
    stickers[1*9+4] = stickers[4*9+4];
    stickers[1*9+5] = stickers[4*9+7];
    // Left-middle-col <- Up-middle-row (temp, reversed)
    stickers[4*9+1] = temp[2];
    stickers[4*9+4] = temp[1];
    stickers[4*9+7] = temp[0];
}
