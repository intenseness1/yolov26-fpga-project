#include "postprocessing.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(TEST_GEMM_BASELINE)
#define GEMM_TOP mask_proto_gemm
#elif defined(TEST_GEMM_OPTIMIZED)
#define GEMM_TOP mask_proto_gemm_optimized
#elif defined(TEST_UPSAMPLE_BASELINE)
#define UPSAMPLE_TOP mask_upsample_bin
#elif defined(TEST_UPSAMPLE_OPTIMIZED)
#define UPSAMPLE_TOP mask_upsample_bin_optimized
#else
#define TEST_NATIVE
#endif

namespace {

using namespace postprocessing;
constexpr double kLogitAbsoluteTolerance = 2e-5;
constexpr double kLogitRelativeTolerance = 2e-5;

template <typename T>
std::vector<T> read_tensor(const std::string& path, std::size_t used, std::size_t capacity) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto bytes = static_cast<std::streamsize>(used * sizeof(T));
    if (!file || file.tellg() != bytes) {
        throw std::runtime_error("Missing fixture or wrong length: " + path);
    }
    std::vector<T> buffer(capacity);
    file.seekg(0);
    if (bytes != 0 && !file.read(reinterpret_cast<char*>(buffer.data()), bytes)) {
        throw std::runtime_error("Could not read " + path);
    }
    return buffer;
}

class Results {
public:
    Results(const std::string& name, int count) : name_(name), count_(count) {}

    void logits(const char* label, const std::vector<float>& actual,
                const std::vector<float>& expected, bool exact = false) {
        const int values = count_ * kPrototypePixels;
        double max_error = 0;
        double sum_error = 0;
        bool pass = true;
        for (int i = 0; i < values; ++i) {
            const double error = std::abs(static_cast<double>(actual[i]) - expected[i]);
            const double limit = exact ? 0 :
                kLogitAbsoluteTolerance + kLogitRelativeTolerance * std::abs(expected[i]);
            pass &= std::isfinite(error) && error <= limit;
            max_error = std::max(max_error, error);
            sum_error += error;
        }
        emit(label, values, max_error, values == 0 ? 0 : sum_error / values, 0, 1, 1, pass);
    }

    void masks(const char* label, const std::vector<unsigned char>& actual,
               const std::vector<unsigned char>& expected) {
        const int values = count_ * kCanvasPixels;
        int different = 0;
        double sum_error = 0;
        double max_error = 0;
        double min_iou = 1.0;
        double sum_iou = 0;
        for (int mask = 0; mask < count_; ++mask) {
            int intersection = 0;
            int union_size = 0;
            for (int i = 0; i < kCanvasPixels; ++i) {
                const int index = mask * kCanvasPixels + i;
                const int error = std::abs(static_cast<int>(actual[index]) - expected[index]);
                different += error != 0;
                sum_error += error;
                max_error = std::max(max_error, static_cast<double>(error));
                intersection += actual[index] == 1 && expected[index] == 1;
                union_size += actual[index] == 1 || expected[index] == 1;
            }
            const double iou = union_size == 0 ? 1.0 :
                static_cast<double>(intersection) / union_size;
            min_iou = std::min(min_iou, iou);
            sum_iou += iou;
        }
        emit(label, values, max_error, values == 0 ? 0 : sum_error / values, different,
             min_iou, count_ == 0 ? 1 : sum_iou / count_, different == 0);
    }

    bool passed() const { return passed_; }

private:
    void emit(const char* label, int values, double max_error, double mean_error,
              int different, double min_iou, double mean_iou, bool pass) {
        std::cout << name_ << ',' << count_ << ',' << label << ',' << values << ','
                  << max_error << ',' << mean_error << ',' << different << ','
                  << min_iou << ',' << mean_iou << ',' << (pass ? "PASS" : "FAIL") << '\n';
        passed_ &= pass;
    }

    std::string name_;
    int count_;
    bool passed_ = true;
};

void check_status(int status) {
    if (status != 0) {
        throw std::runtime_error("Kernel rejected a valid fixture");
    }
}

#ifdef TEST_NATIVE

template <typename Baseline, typename Optimized>
void benchmark(const char* label, Baseline baseline, Optimized optimized) {
    using Clock = std::chrono::steady_clock;
    constexpr int reps = 21;
    double baseline_us[reps];
    double optimized_us[reps];
    for (int rep = 0; rep < reps; ++rep) {
        const auto start = Clock::now();
        check_status(baseline());
        const auto middle = Clock::now();
        check_status(optimized());
        const auto end = Clock::now();
        baseline_us[rep] = std::chrono::duration<double, std::micro>(middle - start).count();
        optimized_us[rep] = std::chrono::duration<double, std::micro>(end - middle).count();
    }
    std::sort(baseline_us, baseline_us + reps);
    std::sort(optimized_us, optimized_us + reps);
    std::cerr << "Native timing (bus, " << reps << " calls per version, median us) "
              << label << " baseline=" << baseline_us[reps / 2]
              << " optimized=" << optimized_us[reps / 2] << '\n';
}

void check_count_limits() {
    for (auto gemm : {mask_proto_gemm, mask_proto_gemm_optimized}) {
        if (gemm(nullptr, nullptr, nullptr, 0) != 0 ||
            gemm(nullptr, nullptr, nullptr, -1) != -1 ||
            gemm(nullptr, nullptr, nullptr, kMaxDetections + 1) != -1) {
            throw std::runtime_error("GEMM count guard failed");
        }
    }
    for (auto upsample : {mask_upsample_bin, mask_upsample_bin_optimized}) {
        if (upsample(nullptr, nullptr, nullptr, 0) != 0 ||
            upsample(nullptr, nullptr, nullptr, -1) != -1 ||
            upsample(nullptr, nullptr, nullptr, kMaxDetections + 1) != -1) {
            throw std::runtime_error("Upsample count guard failed");
        }
    }

    std::vector<float> prototypes(kMaskChannels * kPrototypePixels);
    std::fill_n(prototypes.begin(), kPrototypePixels, 1.0f);
    std::vector<float> coefficients(kMaxDetections * kMaskChannels);
    std::vector<float> logits(kMaxDetections * kPrototypePixels);
    std::vector<float> boxes(kMaxDetections * 4);
    std::vector<unsigned char> masks(kMaxDetections * kCanvasPixels);
    for (int i = 0; i < kMaxDetections; ++i) {
        coefficients[i * kMaskChannels] = i % 2;
        boxes[i * 4 + 2] = kCanvasSize;
        boxes[i * 4 + 3] = kCanvasSize;
    }
    for (auto gemm : {mask_proto_gemm, mask_proto_gemm_optimized}) {
        check_status(gemm(prototypes.data(), coefficients.data(), logits.data(), kMaxDetections));
        for (int i = 0; i < kMaxDetections; ++i) {
            const auto row = logits.begin() + i * kPrototypePixels;
            if (!std::all_of(row, row + kPrototypePixels, [i](float x) { return x == i % 2; })) {
                throw std::runtime_error("GEMM failed for count=300");
            }
        }
    }
    for (auto upsample : {mask_upsample_bin, mask_upsample_bin_optimized}) {
        check_status(upsample(logits.data(), boxes.data(), masks.data(), kMaxDetections));
        for (int i = 0; i < kMaxDetections; ++i) {
            const auto row = masks.begin() + i * kCanvasPixels;
            if (!std::all_of(row, row + kCanvasPixels, [i](unsigned char x) { return x == i % 2; })) {
                throw std::runtime_error("Upsample failed for count=300");
            }
        }
    }
    std::cerr << "Count limits -1, 0, 300, 301 passed for all four kernels\n";
}

#endif

bool test_case(const std::string& fixture_dir, const std::string& name, int count, int capacity) {
    const std::string path = fixture_dir + '/' + name + '/';
    const auto logits_ref = read_tensor<float>(path + "logits.f32", count * kPrototypePixels,
                                                capacity * kPrototypePixels);
    Results result(name, count);

#if defined(GEMM_TOP) || defined(TEST_NATIVE)
    const int prototype_values = kMaskChannels * kPrototypePixels;
    const auto prototypes = read_tensor<float>(path + "prototypes.f32", prototype_values,
                                               prototype_values);
    const auto coefficients = read_tensor<float>(path + "coefficients.f32", count * kMaskChannels,
                                                 capacity * kMaskChannels);
    std::vector<float> logits(capacity * kPrototypePixels, 123.0f);
#endif

#if defined(UPSAMPLE_TOP) || defined(TEST_NATIVE)
    const auto boxes = read_tensor<float>(path + "boxes.f32", count * 4, capacity * 4);
    const auto masks_ref = read_tensor<unsigned char>(path + "masks.u8", count * kCanvasPixels,
                                                      capacity * kCanvasPixels);
    std::vector<unsigned char> masks(capacity * kCanvasPixels, 123);
#endif

#ifdef GEMM_TOP
    check_status(GEMM_TOP(prototypes.data(), coefficients.data(), logits.data(), count));
    result.logits("gemm_vs_torch", logits, logits_ref);
    if (count == 0 && logits.front() != 123.0f) {
        throw std::runtime_error("Empty GEMM changed its output");
    }
#elif defined(UPSAMPLE_TOP)
    check_status(UPSAMPLE_TOP(logits_ref.data(), boxes.data(), masks.data(), count));
    result.masks("upsample_vs_ultralytics", masks, masks_ref);
    if (count == 0 && masks.front() != 123) {
        throw std::runtime_error("Empty upsample changed its output");
    }
#else
    std::vector<float> logits_opt(capacity * kPrototypePixels, 123.0f);
    std::vector<unsigned char> masks_opt(capacity * kCanvasPixels, 123);
    auto gemm_baseline = [&] {
        return mask_proto_gemm(prototypes.data(), coefficients.data(), logits.data(), count);
    };
    auto gemm_optimized = [&] {
        return mask_proto_gemm_optimized(prototypes.data(), coefficients.data(), logits_opt.data(), count);
    };
    auto upsample_baseline = [&](const float* input) {
        return mask_upsample_bin(input, boxes.data(), masks.data(), count);
    };
    auto upsample_optimized = [&](const float* input) {
        return mask_upsample_bin_optimized(input, boxes.data(), masks_opt.data(), count);
    };

    check_status(gemm_baseline());
    check_status(gemm_optimized());
    result.logits("gemm_baseline_vs_torch", logits, logits_ref);
    result.logits("gemm_optimized_vs_torch", logits_opt, logits_ref);
    result.logits("gemm_optimized_vs_baseline", logits_opt, logits, true);

    check_status(upsample_baseline(logits_ref.data()));
    check_status(upsample_optimized(logits_ref.data()));
    result.masks("upsample_baseline_vs_ultralytics", masks, masks_ref);
    result.masks("upsample_optimized_vs_ultralytics", masks_opt, masks_ref);

    check_status(upsample_baseline(logits.data()));
    check_status(upsample_optimized(logits_opt.data()));
    result.masks("pipeline_baseline_vs_ultralytics", masks, masks_ref);
    result.masks("pipeline_optimized_vs_ultralytics", masks_opt, masks_ref);
    result.masks("pipeline_optimized_vs_baseline", masks_opt, masks);
    if (count == 0 && (logits.front() != 123.0f || logits_opt.front() != 123.0f ||
                       masks.front() != 123 || masks_opt.front() != 123)) {
        throw std::runtime_error("Empty fixture changed kernel output");
    }

    if (name == "bus" && std::getenv("POSTPROCESS_BENCHMARK")) {
        benchmark("gemm", gemm_baseline, gemm_optimized);
        benchmark("upsample", [&] { return upsample_baseline(logits_ref.data()); },
                  [&] { return upsample_optimized(logits_ref.data()); });
    }
#endif
    return result.passed();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                      "Fixtures require IEEE-754 binary32");
        const std::uint32_t endian_check = 1;
        if (*reinterpret_cast<const unsigned char*>(&endian_check) != 1) {
            throw std::runtime_error("Fixtures require a little-endian test host");
        }
        if (argc < 2 || argc > 4) {
            throw std::runtime_error("Usage: testbench VECTORS_DIR [CAPACITY [CASE]]");
        }
        const int capacity = argc >= 3 ? std::stoi(argv[2]) : 0;
        if (argc >= 3 && (capacity < 1 || capacity > kMaxDetections)) {
            throw std::runtime_error("Vitis fixture capacity must be in [1, 300]");
        }
        const std::string selected = argc == 4 ? argv[3] : "";
        std::ifstream manifest(std::string(argv[1]) + "/manifest.tsv");
        if (!manifest) {
            throw std::runtime_error("Could not open fixture manifest");
        }
        std::cout << std::setprecision(10)
                  << "case,count,comparison,values,max_abs,mean_abs,differing_pixels,min_iou,mean_iou,status\n";
        bool found = false;
        bool pass = true;
        std::string line;
        while (std::getline(manifest, line)) {
            std::istringstream row(line);
            std::string name;
            std::string extra;
            int count;
            if (!(row >> name >> count) || row >> extra || count < 0 || count > kMaxDetections ||
                name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") != std::string::npos) {
                throw std::runtime_error("Invalid fixture manifest row: " + line);
            }
            if (!selected.empty() && selected != name) {
                continue;
            }
            if (capacity != 0 && count > capacity) {
                throw std::runtime_error("Test fixture exceeds Vitis transfer depth: " + name);
            }
            found = true;
            const int padded_count = std::max(capacity, std::max(1, count));
            pass &= test_case(argv[1], name, count, padded_count);
#ifndef TEST_NATIVE
            // A single-case co-simulation needs two transactions to report an interval.
            if (!selected.empty()) {
                pass &= test_case(argv[1], name, count, padded_count);
            }
#endif
        }
        if (!found) {
            throw std::runtime_error("No test fixtures selected");
        }
#ifdef TEST_NATIVE
        check_count_limits();
#endif
        return pass ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
