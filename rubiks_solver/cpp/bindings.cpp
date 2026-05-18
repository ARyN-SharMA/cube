#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "cube.hpp"

namespace py = pybind11;

PYBIND11_MODULE(cube_core, m) {
    m.doc() = "Fast C++ Rubik's Cube simulation with pybind11";
    
    py::class_<Cube>(m, "Cube")
        .def(py::init<>(), "Create a new solved cube")
        .def("reset", &Cube::reset, "Reset cube to solved state")
        .def("apply_move", &Cube::apply_move, py::arg("move_id"),
             "Apply a move by ID (0-17):\n"
             "0-11: U, U', D, D', F, F', B, B', L, L', R, R'\n"
             "12-17: M, M', E, E', S, S'")
        .def("get_state", &Cube::get_state, 
             "Get cube state as list of 54 sticker values (0-5)")
        .def("set_state", &Cube::set_state, py::arg("state"),
             "Set cube state from list of 54 sticker values")
        .def("is_solved", &Cube::is_solved, 
             "Check if cube is in solved state")
        .def("scramble", &Cube::scramble, py::arg("n_moves"),
             "Apply n random moves to scramble the cube")
        .def("__repr__", &Cube::to_string,
             "String representation showing cube net")
        .def_static("move_name", &Cube::move_name, py::arg("move_id"),
             "Get move name string from move ID");
    
    // Expose constants
    m.attr("N_MOVES") = 18;
    m.attr("N_STICKERS") = 54;
    m.attr("N_COLORS") = 6;
    m.attr("N_FACES") = 6;
    
    // Move name list for convenience
    m.attr("MOVE_NAMES") = std::vector<std::string>{
        "U", "U'", "D", "D'", "F", "F'", "B", "B'", "L", "L'", "R", "R'",
        "M", "M'", "E", "E'", "S", "S'"
    };
}
