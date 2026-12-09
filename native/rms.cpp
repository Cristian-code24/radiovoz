#include <cmath>
#include <cstddef>
#include <cstdint>

extern "C" double radio_pcm16le_dbfs(
    const unsigned char* bytes,
    std::size_t byte_count
) noexcept {
    if (bytes == nullptr || byte_count < 2) {
        return -90.0;
    }

    const std::size_t sample_count = byte_count / 2;
    long double sum_squares = 0.0L;
    for (std::size_t index = 0; index < sample_count; ++index) {
        const std::size_t offset = index * 2;
        const std::uint16_t encoded =
            static_cast<std::uint16_t>(bytes[offset]) |
            (static_cast<std::uint16_t>(bytes[offset + 1]) << 8);
        const std::int32_t sample =
            encoded >= 0x8000 ? static_cast<std::int32_t>(encoded) - 0x10000
                              : static_cast<std::int32_t>(encoded);
        sum_squares += static_cast<long double>(sample) * sample;
    }

    const long double rms =
        std::sqrt(sum_squares / static_cast<long double>(sample_count));
    const long double normalized = rms / 32768.0L;
    const long double floor = 1.0L / 32768.0L;
    const double dbfs =
        20.0 * std::log10(static_cast<double>(normalized > floor ? normalized : floor));
    return dbfs < -90.0 ? -90.0 : dbfs;
}
