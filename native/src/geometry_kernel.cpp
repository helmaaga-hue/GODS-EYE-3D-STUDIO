#include "geometry_kernel.hpp"
#include <cmath>
#include <stdexcept>

namespace gods_eye {
std::vector<float> scale_height_field(HeightFieldView field, GeometryScale scale) {
    if (!field.values || field.rows < 2 || field.cols < 2)
        throw std::invalid_argument("height field must be at least 2x2");
    if (!std::isfinite(scale.relief_height_mm) || scale.relief_height_mm <= 0.0 ||
        !std::isfinite(scale.base_thickness_mm) || scale.base_thickness_mm <= 0.0)
        throw std::invalid_argument("invalid physical height dimensions");

    const std::size_t count = field.rows * field.cols;
    std::vector<float> result(count);
    for (std::size_t i = 0; i < count; ++i) {
        const float h = field.values[i];
        if (!std::isfinite(h))
            throw std::invalid_argument("height field contains non-finite values");
        const float normalized = h < 0.0f ? 0.0f : (h > 1.0f ? 1.0f : h);
        result[i] = static_cast<float>(scale.base_thickness_mm +
                                      normalized * scale.relief_height_mm);
    }
    return result;
}
}
