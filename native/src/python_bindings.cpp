#include "geometry_kernel.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_gods_eye_native, m) {
    m.doc() = "Optional CPU geometry kernels for GOD'S EYE";
    m.def("scale_height_field", [](py::array_t<float, py::array::c_style | py::array::forcecast> input,
                                    double relief_height_mm, double base_thickness_mm) {
        auto b = input.request();
        if (b.ndim != 2) throw std::invalid_argument("input must be a 2D array");
        gods_eye::HeightFieldView view{
            static_cast<const float*>(b.ptr),
            static_cast<std::size_t>(b.shape[0]),
            static_cast<std::size_t>(b.shape[1])
        };
        gods_eye::GeometryScale scale{1.0, 1.0, relief_height_mm, base_thickness_mm};
        auto values = gods_eye::scale_height_field(view, scale);
        py::array_t<float> output({b.shape[0], b.shape[1]});
        auto out = output.mutable_unchecked<2>();
        for (py::ssize_t r = 0; r < b.shape[0]; ++r)
            for (py::ssize_t c = 0; c < b.shape[1]; ++c)
                out(r, c) = values[static_cast<std::size_t>(r * b.shape[1] + c)];
        return output;
    }, py::arg("height_field"), py::arg("relief_height_mm"), py::arg("base_thickness_mm"));
}
