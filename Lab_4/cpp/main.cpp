#include <torch/script.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Bytes = std::vector<uint8_t>;
using Symbols = std::vector<int16_t>;
using Tables = std::vector<std::vector<int32_t>>;

constexpr int SIZE = 128;
constexpr int PIXELS = SIZE * SIZE;
constexpr int CHANNELS = 96;
constexpr int PLANE = 8 * 8;
constexpr int SYMBOL_COUNT = CHANNELS * PLANE;
constexpr int LIMIT = 255;
constexpr uint64_t TOTAL = 65536;
constexpr uint64_t HALF = uint64_t{1} << 31;
constexpr uint64_t QUARTER = uint64_t{1} << 30;
constexpr uint64_t MAX_CODE = (uint64_t{1} << 32) - 1;
constexpr int VALIDATION_COUNT = 500;
constexpr int BATCH = 16;

// Читает валидационную выборку RGB из массива NumPy
torch::Tensor read_images(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    std::array<unsigned char, 10> header{};
    input.read(reinterpret_cast<char*>(header.data()), header.size());
    if (!input || header[0] != 0x93 || header[1] != 'N' ||
        header[2] != 'U' || header[3] != 'M' || header[4] != 'P' ||
        header[5] != 'Y' || header[6] != 1 || header[7] != 0) {
        throw std::runtime_error("Invalid NPY file");
    }
    const size_t header_size = header[8] + 256 * header[9];
    std::string description(header_size, '\0');
    input.read(description.data(), header_size);
    if (description.find("'|u1'") == std::string::npos ||
        description.find("'fortran_order': False") == std::string::npos ||
        description.find("(500, 128, 128, 3)") == std::string::npos) {
        throw std::runtime_error("Unexpected array type or dimensions");
    }
    auto images = torch::empty(
        {VALIDATION_COUNT, SIZE, SIZE, 3}, torch::kUInt8);
    input.read(static_cast<char*>(images.data_ptr()), images.nbytes());
    if (!input || input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("Unexpected NPY size");
    }
    return images;
}

// Копирует накопленные частоты из экспортированной модели
Tables read_tables(torch::jit::Module& model) {
    auto tensor = model.attr("cdf").toTensor().contiguous();
    TORCH_CHECK(tensor.sizes() == torch::IntArrayRef({CHANNELS, 2 * LIMIT + 2}));
    TORCH_CHECK(tensor.scalar_type() == torch::kInt32);
    auto values = tensor.accessor<int32_t, 2>();
    Tables tables(CHANNELS);
    for (int c = 0; c < CHANNELS; ++c) {
        for (int i = 0; i < 2 * LIMIT + 2; ++i) {
            tables[c].push_back(values[c][i]);
        }
        TORCH_CHECK(tables[c].front() == 0 && tables[c].back() == TOTAL);
        for (size_t i = 1; i < tables[c].size(); ++i) {
            TORCH_CHECK(tables[c][i] > tables[c][i - 1]);
        }
    }
    return tables;
}

// Преобразует латент в арифметически закодированный поток
Bytes encode_symbols(const int16_t* symbols, const Tables& tables,
                     int rate_id) {
    uint64_t low = 0, high = MAX_CODE;
    size_t pending = 0;
    Bytes bits;
    auto emit = [&](uint8_t bit) {
        bits.push_back(bit);
        bits.insert(bits.end(), pending, 1 - bit);
        pending = 0;
    };
    for (int position = 0; position < SYMBOL_COUNT; ++position) {
        const auto& table = tables[position / PLANE];
        const int index = symbols[position] + LIMIT;
        if (index < 0 || index > 2 * LIMIT) {
            throw std::runtime_error("Latent value outside the coding range");
        }
        const uint64_t width = high - low + 1;
        high = low + width * table[index + 1] / TOTAL - 1;
        low += width * table[index] / TOTAL;
        // Перенормировка интервала
        while (true) {
            if (high < HALF) {
                emit(0);
            } else if (low >= HALF) {
                emit(1);
                low -= HALF;
                high -= HALF;
            } else if (low >= QUARTER && high < 3 * QUARTER) {
                ++pending;
                low -= QUARTER;
                high -= QUARTER;
            } else {
                break;
            }
            low *= 2;
            high = 2 * high + 1;
        }
    }
    ++pending;
    emit(low >= QUARTER ? 1 : 0);
    Bytes stream{'V', 'A', 'E', static_cast<uint8_t>(rate_id)};
    for (size_t start = 0; start < bits.size(); start += 8) {
        uint8_t byte = 0;
        for (size_t i = 0; i < 8; ++i) {
            byte <<= 1;
            if (start + i < bits.size()) {
                byte |= bits[start + i];
            }
        }
        stream.push_back(byte);
    }
    return stream;
}

// Восстанавливает все символы латента из сжатого потока
Symbols decode_symbols(const Bytes& stream, const Tables& tables,
                       int rate_id) {
    if (stream.size() < 5 || stream[0] != 'V' || stream[1] != 'A' ||
        stream[2] != 'E' || stream[3] != rate_id) {
        throw std::runtime_error("Invalid stream header");
    }
    size_t bit_position = 32;
    auto read_bit = [&]() -> uint64_t {
        if (bit_position >= stream.size() * 8) {
            return 0;
        }
        const auto bit = (stream[bit_position / 8] >>
                          (7 - bit_position % 8)) & 1;
        ++bit_position;
        return bit;
    };
    uint64_t code = 0, low = 0, high = MAX_CODE;
    for (int i = 0; i < 32; ++i) {
        code = 2 * code + read_bit();
    }
    Symbols symbols;
    symbols.reserve(SYMBOL_COUNT);
    for (int position = 0; position < SYMBOL_COUNT; ++position) {
        const auto& table = tables[position / PLANE];
        const uint64_t width = high - low + 1;
        const auto value = ((code - low + 1) * TOTAL - 1) / width;
        const auto index = std::upper_bound(table.begin(), table.end(), value)
                           - table.begin() - 1;
        if (index < 0 || index > 2 * LIMIT) {
            throw std::runtime_error("Invalid arithmetic code");
        }
        symbols.push_back(static_cast<int16_t>(index - LIMIT));
        high = low + width * table[index + 1] / TOTAL - 1;
        low += width * table[index] / TOTAL;
        while (true) {
            if (high < HALF) {
                // Старший бит уже определён
            } else if (low >= HALF) {
                low -= HALF;
                high -= HALF;
                code -= HALF;
            } else if (low >= QUARTER && high < 3 * QUARTER) {
                low -= QUARTER;
                high -= QUARTER;
                code -= QUARTER;
            } else {
                break;
            }
            low *= 2;
            high = 2 * high + 1;
            code = 2 * code + read_bit();
        }
    }
    return symbols;
}

// Сохраняет поток одного изображения для проверки сжатого файла
void write_stream(const fs::path& path, const Bytes& stream) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(stream.data()), stream.size());
    if (!file) {
        throw std::runtime_error("Cannot write compressed image");
    }
}

// Проверяет совместимость потока Python с арифметическим кодером C++
void verify_reference(const fs::path& path, const Tables& tables, int rate_id) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Missing Python example: " + path.string());
    }
    Bytes stream((std::istreambuf_iterator<char>(file)),
                 std::istreambuf_iterator<char>());
    auto symbols = decode_symbols(stream, tables, rate_id);
    TORCH_CHECK(encode_symbols(symbols.data(), tables, rate_id) == stream);
}

// Сжимает и восстанавливает все изображения одним режимом кодека
void evaluate(int rate_id, const torch::Tensor& images,
              const fs::path& models, const fs::path& references,
              const fs::path& destination, std::ofstream& sizes) {
    torch::NoGradGuard guard;
    const auto suffix = std::to_string(rate_id);
    auto model = torch::jit::load((models / ("vae_" + suffix + ".pt")).string(),
                                  torch::kCPU);
    model.eval();
    auto tables = read_tables(model);
    verify_reference(references / ("example_" + suffix + ".vae"),
                     tables, rate_id);
    std::ofstream output(destination / ("restored_" + suffix + ".rgb"),
                         std::ios::binary);
    if (!output) {
        throw std::runtime_error("Cannot create reconstruction file");
    }
    size_t total_bytes = 0;
    for (int start = 0; start < VALIDATION_COUNT; start += BATCH) {
        const int count = std::min(BATCH, VALIDATION_COUNT - start);
        auto x = images.narrow(0, start, count).permute({0, 3, 1, 2})
                     .to(torch::kFloat32).div_(255.0);
        auto y = model.get_method("encode")({x}).toTensor()
                     .to(torch::kInt16).contiguous();
        TORCH_CHECK(y.sizes() == torch::IntArrayRef({count, CHANNELS, 8, 8}));
        auto recovered = torch::empty_like(y);
        for (int image = 0; image < count; ++image) {
            const auto* symbols = y[image].data_ptr<int16_t>();
            auto stream = encode_symbols(symbols, tables, rate_id);
            auto decoded = decode_symbols(stream, tables, rate_id);
            TORCH_CHECK(std::equal(decoded.begin(), decoded.end(), symbols));
            std::copy(decoded.begin(), decoded.end(),
                      recovered[image].data_ptr<int16_t>());
            total_bytes += stream.size();
            sizes << rate_id << ',' << start + image << ',' << stream.size()
                  << '\n';
            if (start == 0 && image == 0) {
                write_stream(destination / ("cpp_" + suffix + ".vae"), stream);
            }
        }
        auto restored = model.get_method("decode")({recovered.to(torch::kFloat32)})
                            .toTensor().mul(255).round().clamp(0, 255)
                            .to(torch::kUInt8).permute({0, 2, 3, 1}).contiguous();
        output.write(static_cast<const char*>(restored.data_ptr()),
                     restored.nbytes());
        if (!output) {
            throw std::runtime_error("Cannot write reconstruction");
        }
    }
    sizes.flush();
    std::cout << "VAE " << rate_id << ": " << VALIDATION_COUNT
              << " images, BPP = " << std::setprecision(7)
              << 8.0 * total_bytes / (VALIDATION_COUNT * PIXELS)
              << ", streams verified" << std::endl;
}

// Запускает кодек для всех четырёх обученных моделей
int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Usage: vae_codec <validation.npy> <models> <references> "
                  << "<output>\n";
        return 1;
    }
    try {
        torch::set_num_threads(4);
        torch::set_num_interop_threads(2);
        auto images = read_images(argv[1]);
        const fs::path destination(argv[4]);
        fs::create_directories(destination);
        std::ofstream sizes(destination / "cpp_bytes.csv");
        if (!sizes) {
            throw std::runtime_error("Cannot write results");
        }
        sizes << "rate_id,image_id,bytes\n";
        for (int rate_id = 0; rate_id < 4; ++rate_id) {
            evaluate(rate_id, images, argv[2], argv[3], destination, sizes);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
