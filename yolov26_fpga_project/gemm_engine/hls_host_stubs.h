#ifndef HLS_HOST_STUBS_H
#define HLS_HOST_STUBS_H

#include <cstdint>
#include <cstring>
#include <queue>

using int9_t  = int16_t;
using acc32_t = int32_t;

namespace hls {
template <typename T>
class stream {
public:
    void write(const T& v) { q_.push(v); }
    T read() {
        T v = q_.front();
        q_.pop();
        return v;
    }
    bool empty() const { return q_.empty(); }
private:
    std::queue<T> q_;
};
} // namespace hls

// Host-side wrappers for Vitis HLS wide integer types so the kernel can be
// compiled and verified natively with g++ when Vitis HLS is not present.

struct word128_t {
    uint8_t bytes[16];

    word128_t() {
        std::memset(bytes, 0, sizeof(bytes));
    }
};

struct word256_t {
    uint8_t bytes[32];

    word256_t() {
        std::memset(bytes, 0, sizeof(bytes));
    }
};

inline word128_t make_zero_word128() {
    word128_t w;
    return w;
}

inline word128_t get_lo128(const word256_t& w) {
    word128_t out;
    std::memcpy(out.bytes, w.bytes, 16);
    return out;
}

inline word128_t get_hi128(const word256_t& w) {
    word128_t out;
    std::memcpy(out.bytes, w.bytes + 16, 16);
    return out;
}

inline void set_lo128(word256_t& dst, const word128_t& src) {
    std::memcpy(dst.bytes, src.bytes, 16);
}

inline void set_hi128(word256_t& dst, const word128_t& src) {
    std::memcpy(dst.bytes + 16, src.bytes, 16);
}

inline int8_t get_lane_i8(const word128_t& w, int lane) {
    return static_cast<int8_t>(w.bytes[lane]);
}

inline uint8_t get_lane_u8(const word128_t& w, int lane) {
    return w.bytes[lane];
}

inline void set_lane_i8(word128_t& w, int lane, int8_t val) {
    w.bytes[lane] = static_cast<uint8_t>(val);
}

inline void set_lane_u8(word128_t& w, int lane, uint8_t val) {
    w.bytes[lane] = val;
}

inline int16_t get_lane_i16(const word128_t& w, int lane) {
    int16_t val = 0;
    std::memcpy(&val, w.bytes + lane * 2, sizeof(int16_t));
    return val;
}

inline void set_lane_i16(word128_t& w, int lane, int16_t val) {
    std::memcpy(w.bytes + lane * 2, &val, sizeof(int16_t));
}

inline int32_t get_lane_i32(const word128_t& w, int lane) {
    int32_t val = 0;
    std::memcpy(&val, w.bytes + lane * 4, sizeof(int32_t));
    return val;
}

inline void set_lane_i32(word128_t& w, int lane, int32_t val) {
    std::memcpy(w.bytes + lane * 4, &val, sizeof(int32_t));
}

#endif // HLS_HOST_STUBS_H
