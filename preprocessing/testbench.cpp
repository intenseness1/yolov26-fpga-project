#include "preprocessing.h"

#if defined(TEST_LETTERBOX_WIDE)
#include "resize_wide.h"
#endif

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
template <typename T>
std::vector<T> read_binary(const std::string& path, std::size_t count) {
    std::vector<T> data(count);
    std::ifstream file(path, std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(data.data()), count * sizeof(T)) ||
        file.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error("Unexpected file size: " + path);
    }
    return data;
}

template <typename T>
void write_binary(const std::string& path, const std::vector<T>& data) {
    std::ofstream file(path, std::ios::binary);
    if (!file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T))) {
        throw std::runtime_error("Cannot write " + path);
    }
}

struct Errors {
    unsigned maximum = 0;
    std::size_t count = 0;
    std::size_t mismatches = 0;
    uint64_t total = 0;

    void add(int actual, int expected) {
        const auto error = static_cast<unsigned>(std::abs(actual - expected));
        maximum = std::max(maximum, error);
        ++count;
        mismatches += error != 0;
        total += error;
    }

    bool print(const std::string& name, const char* comparison, unsigned tolerance, bool metadata_ok) const {
        const bool passed = maximum <= tolerance && metadata_ok;
        std::cout << model_size << ',' << name << ',' << comparison << ',' << maximum << ','
                  << std::setprecision(10) << double(total) / count << ',' << mismatches << ','
                  << 100.0 * mismatches / count << ',' << count << ',' << tolerance << ','
                  << (metadata_ok ? "yes" : "no") << ',' << (passed ? "PASS" : "FAIL") << '\n';
        return passed;
    }
};

Errors compare_images(const std::vector<BgrPixel>& actual, const std::vector<BgrPixel>& expected) {
    Errors errors;
    for (int pixel = 0; pixel < model_pixels; ++pixel) {
        for (int shift = 0; shift < 24; shift += 8) {
            errors.add((actual[pixel] >> shift) & 255, (expected[pixel] >> shift) & 255);
        }
    }
    return errors;
}

Errors compare_tensor(const std::vector<int8_t>& actual, const std::vector<int8_t>& expected) {
    Errors errors;
    for (int i = 0; i < 3 * model_pixels; ++i) {
        errors.add(actual[i], expected[i]);
    }
    return errors;
}

using Resize = decltype(&letterbox_resize);
using Quantize = decltype(&norm_quant_stream);

bool test_resize(const std::string& directory, Resize kernel, const char* label,
                 const std::string& dump, bool compare_baseline = false) {
    std::ifstream suite(directory + "/resize.txt");
    if (!suite) {
        throw std::runtime_error("Missing resize suite: " + directory);
    }
    bool passed = true;
    int cases = 0;
    std::string name;
    int width, height;
    while (suite >> name >> width >> height) {
        ++cases;
        const auto prefix = directory + "/" + name;
        auto input = read_binary<BgrPixel>(prefix + ".input", width * height);
#if defined(TEST_LETTERBOX) || defined(TEST_LETTERBOX_OPTIMIZED)
        // The co-simulation AXI adapter copies the configured input depth.
        input.resize(max_image_pixels);
#endif
        const auto expected = read_binary<BgrPixel>(prefix + ".letterbox", model_pixels);
        const auto expected_meta = read_binary<int>(prefix + ".meta", letterbox_field_count);
        std::vector<BgrPixel> output(model_pixels);
        std::vector<int> metadata(letterbox_field_count);
        // Vitis HLS 2023.1 instruments direct calls to the selected top for co-simulation.
#if defined(TEST_LETTERBOX)
        (void)kernel;
        const int status = letterbox_resize(input.data(), width, height, output.data(), metadata.data());
#elif defined(TEST_LETTERBOX_OPTIMIZED)
        (void)kernel;
        const int status = letterbox_resize_optimized(input.data(), width, height, output.data(), metadata.data());
#elif defined(TEST_LETTERBOX_WIDE)
        (void)kernel;
        std::vector<WideBgrWord> packed(max_wide_image_words, WideBgrWord{});
        for (std::size_t index = 0; index < input.size(); ++index) {
            set_wide_pixel(packed[index / 4], index % 4, input[index]);
        }
        const int status = letterbox_resize_wide(packed.data(), width, height, output.data(), metadata.data());
#if !defined(YOLO_VITIS_WIDE)
        std::vector<BgrPixel> original(model_pixels);
        std::vector<int> original_meta(letterbox_field_count);
        const int original_status =
            letterbox_resize_optimized(input.data(), width, height, original.data(), original_meta.data());
        passed &= compare_images(output, original).print(name, "wide_vs_original_optimized", 0,
                                                           original_status == 0 && metadata == original_meta);
#endif
#else
        const int status = kernel(input.data(), width, height, output.data(), metadata.data());
#endif
        const bool metadata_ok = status == 0 && metadata == expected_meta;
        // Padding and the unused high byte must be exact, independent of interpolation tolerance.
        bool format_ok = true;
        for (int i = 0; i < model_pixels; ++i) {
            const int x = i % model_size;
            const int y = i / model_size;
            const bool padding = x < expected_meta[pad_left] || x >= model_size - expected_meta[pad_right] ||
                                 y < expected_meta[pad_top] || y >= model_size - expected_meta[pad_bottom];
            format_ok &= output[i] >> 24 == 0 && (!padding || output[i] == 0x00727272U);
        }
        passed &= compare_images(output, expected).print(name, label, 1, metadata_ok && format_ok);
#if !defined(TEST_LETTERBOX) && !defined(TEST_LETTERBOX_OPTIMIZED) && !defined(TEST_LETTERBOX_WIDE) && !defined(TEST_QUANT) && !defined(TEST_QUANT_OPTIMIZED)
        if (compare_baseline) {
            std::vector<BgrPixel> baseline(model_pixels);
            std::vector<int> baseline_meta(letterbox_field_count);
            const int result = letterbox_resize(input.data(), width, height, baseline.data(), baseline_meta.data());
            passed &= compare_images(output, baseline).print(name, "resize_optimized_vs_baseline", 0,
                                                             result == 0 && metadata == baseline_meta);
        }
        if (!dump.empty() && name == "bus") {
            write_binary(dump + "/" + label + ".bgr", output);
            std::vector<int8_t> rgb(3 * model_pixels);
            const int result = norm_quant_stream_optimized(output.data(), 1U << quant_fraction_bits, -128,
                rgb.data(), rgb.data() + model_pixels, rgb.data() + 2 * model_pixels);
            if (result != 0) {
                throw std::runtime_error("Bus pipeline quantization failed");
            }
            write_binary(dump + "/" + label + ".int8", rgb);
        }
#else
        (void)dump;
        (void)compare_baseline;
#endif
    }
    if (!suite.eof() || cases == 0) {
        throw std::runtime_error("Invalid or empty resize suite");
    }
    // Fully sized buffers are required by RTL co-simulation even when controls are invalid.
#if !defined(TEST_LETTERBOX) && !defined(TEST_LETTERBOX_OPTIMIZED) && !defined(TEST_LETTERBOX_WIDE)
    BgrPixel pixel = 42;
    int meta = 42;
    for (const int invalid : {-1, 0, max_image_side + 1}) {
        const int status = kernel(&pixel, invalid, 1, &pixel, &meta);
        passed &= status == -1 && pixel == 42 && meta == 42;
        passed &= kernel(&pixel, 1, invalid, &pixel, &meta) == -1 && pixel == 42 && meta == 42;
    }
#endif
    return passed;
}

bool test_quant(const std::string& directory, Quantize kernel, const char* label,
                bool compare_baseline = false) {
    std::ifstream suite(directory + "/quant.txt");
    if (!suite) {
        throw std::runtime_error("Missing quantization suite: " + directory);
    }
    bool passed = true;
    int cases = 0;
    std::string name;
    uint32_t gain;
    int zero_point;
    while (suite >> name >> gain >> zero_point) {
        ++cases;
        const auto prefix = directory + "/" + name;
        const auto input = read_binary<BgrPixel>(prefix + ".input", model_pixels);
        const auto expected = read_binary<int8_t>(prefix + ".int8", 3 * model_pixels);
        std::vector<int8_t> output(3 * model_pixels);
        auto* red = output.data();
        auto* green = red + model_pixels;
        auto* blue = green + model_pixels;
#if defined(TEST_QUANT)
        (void)kernel;
        const int status = norm_quant_stream(input.data(), gain, zero_point, red, green, blue);
#elif defined(TEST_QUANT_OPTIMIZED)
        (void)kernel;
        const int status = norm_quant_stream_optimized(input.data(), gain, zero_point, red, green, blue);
#else
        const int status = kernel(input.data(), gain, zero_point, red, green, blue);
#endif
        passed &= compare_tensor(output, expected).print(name, label, 0, status == 0);
#if !defined(TEST_LETTERBOX) && !defined(TEST_LETTERBOX_OPTIMIZED) && !defined(TEST_LETTERBOX_WIDE) && !defined(TEST_QUANT) && !defined(TEST_QUANT_OPTIMIZED)
        if (compare_baseline) {
            std::vector<int8_t> baseline(3 * model_pixels);
            const int result = norm_quant_stream(input.data(), gain, zero_point, baseline.data(),
                baseline.data() + model_pixels, baseline.data() + 2 * model_pixels);
            passed &= compare_tensor(output, baseline).print(name, "quant_optimized_vs_baseline", 0, result == 0);
        }
#else
        (void)compare_baseline;
#endif
    }
    if (!suite.eof() || cases == 0) {
        throw std::runtime_error("Invalid or empty quantization suite");
    }
#if !defined(TEST_QUANT) && !defined(TEST_QUANT_OPTIMIZED)
    const BgrPixel pixel = 42;
    int8_t r = 42, g = 42, b = 42;
    passed &= kernel(&pixel, 0, 0, &r, &g, &b) == -1;
    passed &= kernel(&pixel, max_quant_gain + 1, 0, &r, &g, &b) == -1;
    passed &= kernel(&pixel, 1, -129, &r, &g, &b) == -1;
    passed &= kernel(&pixel, 1, 128, &r, &g, &b) == -1;
    passed &= r == 42 && g == 42 && b == 42;
#endif
    return passed;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: testbench VECTOR_DIRECTORY [BUS_OUTPUT_DIRECTORY]\n";
        return 2;
    }
    try {
        const std::string directory = argv[1];
        std::cout << "size,case,comparison,max_abs_error,mean_abs_error,mismatches,"
                     "mismatch_pct,value_count,tolerance,metadata_and_format,verdict\n";
#if defined(TEST_LETTERBOX)
        const bool passed = test_resize(directory, letterbox_resize, "resize_baseline_vs_ultralytics", "");
#elif defined(TEST_LETTERBOX_OPTIMIZED)
        const bool passed = test_resize(directory, letterbox_resize_optimized, "resize_optimized_vs_ultralytics", "");
#elif defined(TEST_LETTERBOX_WIDE)
        const bool passed = test_resize(directory, nullptr, "wide_vs_ultralytics", "");
#elif defined(TEST_QUANT)
        const bool passed = test_quant(directory, norm_quant_stream, "quant_baseline_vs_numpy");
#elif defined(TEST_QUANT_OPTIMIZED)
        const bool passed = test_quant(directory, norm_quant_stream_optimized, "quant_optimized_vs_numpy");
#else
        const std::string dump = argc == 3 ? argv[2] : "";
        bool passed = test_resize(directory, letterbox_resize, "resize_baseline_vs_ultralytics", dump);
        passed &= test_resize(directory, letterbox_resize_optimized, "resize_optimized_vs_ultralytics", dump, true);
        passed &= test_quant(directory, norm_quant_stream, "quant_baseline_vs_numpy");
        passed &= test_quant(directory, norm_quant_stream_optimized, "quant_optimized_vs_numpy", true);
#endif
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
