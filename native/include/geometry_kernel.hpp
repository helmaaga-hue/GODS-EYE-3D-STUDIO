#pragma once
#include <cstddef>
#include <vector>

namespace gods_eye {
struct HeightFieldView {
    const float* values;
    std::size_t rows;
    std::size_t cols;
};

struct GeometryScale {
    double length_mm;
    double width_mm;
    double relief_height_mm;
    double base_thickness_mm;
};

// CPU reference kernel. Input is a normalized row-major height field.
// Returns top-surface Z values in millimetres; mesh topology remains owned
// by the Python Geometry Engine until the native kernel is fully validated.
std::vector<float> scale_height_field(HeightFieldView field, GeometryScale scale);
}
