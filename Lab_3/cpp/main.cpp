#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace F = torch::nn::functional;

constexpr int SEED = 42;
constexpr int EPOCHS = 10;
constexpr int BATCH = 128;
constexpr int N_BASE = 10000;
constexpr int EPOCH_SIZE = 16000;
constexpr double LEARNING_RATE = 0.001;
constexpr double CLIP_THRESHOLD = 0.1;

struct Dataset {
    torch::Tensor images, labels, train, validation, monitor;
};

struct Metrics {
    double loss, accuracy;
};

// Читает массив NumPy версии 1.0 в заранее выделенный тензор
void read_npy(const fs::path& path, torch::Tensor tensor,
              const std::string& dtype) {
    std::ifstream input(path, std::ios::binary);
    std::array<unsigned char, 10> header{};
    input.read(reinterpret_cast<char*>(header.data()), header.size());
    if (!input || header[0] != 0x93 || header[1] != 'N' ||
        header[2] != 'U' || header[3] != 'M' || header[4] != 'P' ||
        header[5] != 'Y' || header[6] != 1 || header[7] != 0) {
        throw std::runtime_error("Invalid NPY file: " + path.string());
    }
    const size_t header_size = header[8] + 256 * header[9];
    std::string description(header_size, '\0');
    input.read(description.data(), header_size);
    if (description.find(dtype) == std::string::npos ||
        description.find("'fortran_order': False") == std::string::npos) {
        throw std::runtime_error("Unexpected NPY type: " + path.string());
    }
    input.read(static_cast<char*>(tensor.data_ptr()), tensor.nbytes());
    if (!input || input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("Unexpected NPY size: " + path.string());
    }
}

// Загружает изображения, метки и общие индексы выборок
Dataset load_data(const fs::path& folder) {
    const std::array<std::string, 4> names{
        "gaussian_noise", "shot_noise", "impulse_noise", "speckle_noise"};
    auto images = torch::empty({200000, 32, 32, 3}, torch::kUInt8);
    for (int i = 0; i < 4; ++i) {
        read_npy(folder / (names[i] + ".npy"),
                 images.narrow(0, i * 50000, 50000), "|u1");
    }
    auto labels = torch::empty({50000}, torch::kUInt8);
    auto train = torch::empty({EPOCHS, EPOCH_SIZE}, torch::kInt32);
    auto validation = torch::empty({40000}, torch::kInt32);
    auto monitor = torch::empty({4000}, torch::kInt32);
    read_npy(folder / "labels.npy", labels, "|u1");
    read_npy(folder / "train_order.npy", train, "<i4");
    read_npy(folder / "val_ids.npy", validation, "<i4");
    read_npy(folder / "monitor_ids.npy", monitor, "<i4");
    return {images, labels.narrow(0, 0, N_BASE).to(torch::kInt64),
            train.to(torch::kInt64), validation.to(torch::kInt64),
            monitor.to(torch::kInt64)};
}

// Полносвязный слой с обучаемым факторизованным шумом
struct NoisyDenseImpl : torch::nn::Module {
    torch::Tensor weight_mu, bias_mu, weight_sigma, bias_sigma;

    // Создаёт средние параметры и масштабы шума
    NoisyDenseImpl(int inputs, int outputs) {
        const double bound = 1.0 / std::sqrt(inputs);
        weight_mu = register_parameter(
            "weight_mu", torch::empty({outputs, inputs}));
        bias_mu = register_parameter("bias_mu", torch::empty({outputs}));
        weight_sigma = register_parameter(
            "weight_sigma", torch::full({outputs, inputs}, 0.5 * bound));
        bias_sigma = register_parameter(
            "bias_sigma", torch::full({outputs}, 0.5 / std::sqrt(outputs)));
        torch::NoGradGuard guard;
        weight_mu.uniform_(-bound, bound);
        bias_mu.uniform_(-bound, bound);
    }

    // Генерирует вектор факторизованного гауссовского шума
    torch::Tensor factor(int64_t size) const {
        auto noise = torch::randn({size}, weight_mu.options());
        return noise.sign() * noise.abs().sqrt();
    }

    // Использует возмущённые параметры при обучении и средние при оценке
    torch::Tensor forward(const torch::Tensor& inputs) {
        if (!is_training()) {
            return F::linear(inputs, weight_mu, bias_mu);
        }
        auto noise_in = factor(weight_mu.size(1));
        auto noise_out = factor(weight_mu.size(0));
        auto weight = weight_mu + weight_sigma * torch::outer(noise_out,
                                                              noise_in);
        auto bias = bias_mu + bias_sigma * noise_out;
        return F::linear(inputs, weight, bias);
    }
};
TORCH_MODULE(NoisyDense);

struct ClassifierImpl : torch::nn::Module {
    torch::nn::Sequential features{nullptr};
    torch::nn::Linear dense1{nullptr}, dense2{nullptr};
    NoisyDense noisy1{nullptr}, noisy2{nullptr};
    bool noisy;

    // Создаёт свёрточную часть и два полносвязных слоя
    explicit ClassifierImpl(bool use_noise) : noisy(use_noise) {
        features = register_module("features", torch::nn::Sequential());
        features->push_back(torch::nn::AvgPool2d(2));
        int inputs = 3;
        for (int outputs : {24, 48, 64}) {
            auto conv = torch::nn::Conv2d(
                torch::nn::Conv2dOptions(inputs, outputs, 3)
                    .padding(1).bias(false));
            torch::nn::init::xavier_uniform_(conv->weight);
            features->push_back(conv);
            features->push_back(torch::nn::BatchNorm2d(
                torch::nn::BatchNorm2dOptions(outputs)
                    .eps(1e-3).momentum(0.01)));
            features->push_back(torch::nn::ReLU());
            if (outputs != 64) {
                features->push_back(torch::nn::MaxPool2d(2));
            }
            inputs = outputs;
        }
        if (noisy) {
            noisy1 = register_module("noisy1", NoisyDense(1024, 128));
            noisy2 = register_module("noisy2", NoisyDense(128, 10));
        } else {
            dense1 = register_module("dense1", torch::nn::Linear(1024, 128));
            dense2 = register_module("dense2", torch::nn::Linear(128, 10));
        }
    }

    // Вычисляет логиты классов по входному пакету
    torch::Tensor forward(const torch::Tensor& inputs) {
        auto x = features->forward(inputs).flatten(1);
        if (noisy) {
            return noisy2->forward(torch::relu(noisy1->forward(x)));
        }
        return dense2->forward(torch::relu(dense1->forward(x)));
    }
};
TORCH_MODULE(Classifier);

class AdamClip {
    std::vector<torch::Tensor> parameters, first, second;
    int step_number = 0;
    double threshold;

public:
    // Инициализирует моменты Adam для всех параметров
    explicit AdamClip(std::vector<torch::Tensor> values,
                      double clip_threshold = CLIP_THRESHOLD)
        : parameters(std::move(values)), threshold(clip_threshold) {
        for (const auto& value : parameters) {
            first.push_back(torch::zeros_like(value));
            second.push_back(torch::zeros_like(value));
        }
    }

    // Обновляет моменты и обрезает адаптированное направление
    void step(double lr) {
        torch::NoGradGuard guard;
        ++step_number;
        const double correction1 = 1 - std::pow(0.9, step_number);
        const double correction2 = 1 - std::pow(0.999, step_number);
        for (size_t i = 0; i < parameters.size(); ++i) {
            auto gradient = parameters[i].grad();
            first[i].mul_(0.9).add_(gradient, 0.1);
            second[i].mul_(0.999).addcmul_(gradient, gradient, 0.001);
            auto denominator = (second[i] / correction2).sqrt().add_(1e-8);
            auto update = (first[i] / denominator).clamp_(
                -threshold, threshold);
            parameters[i].add_(update, -lr / correction1);
        }
    }
};

// Формирует пакет изображений NCHW и меток исходных изображений
std::pair<torch::Tensor, torch::Tensor> make_batch(
    const Dataset& data, const torch::Tensor& ids) {
    auto x = data.images.index_select(0, ids)
        .permute({0, 3, 1, 2}).to(torch::kFloat32).div_(255.0);
    auto y = data.labels.index_select(0, torch::remainder(ids, N_BASE));
    return {x, y};
}

// Рассчитывает среднюю потерю и точность на заданной выборке
Metrics evaluate(Classifier& model, const Dataset& data,
                 const torch::Tensor& indices) {
    torch::NoGradGuard guard;
    model->eval();
    double loss = 0, correct = 0;
    for (int64_t start = 0; start < indices.size(0); start += BATCH) {
        const auto count = std::min<int64_t>(BATCH, indices.size(0) - start);
        auto [x, y] = make_batch(data, indices.narrow(0, start, count));
        auto logits = model->forward(x);
        loss += F::cross_entropy(logits, y).item<double>() * count;
        correct += logits.argmax(1).eq(y).sum().item<double>();
    }
    return {loss / indices.size(0), correct / indices.size(0)};
}

// Вычисляет глобальную норму градиентов
double gradient_norm(const std::vector<torch::Tensor>& parameters) {
    double sum = 0;
    for (const auto& p : parameters) {
        sum += p.grad().square().sum().item<double>();
    }
    return std::sqrt(sum);
}

// Находит медиану нормы на первой эпохе базовой Noisy Net
double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    return (values[(n - 1) / 2] + values[n / 2]) / 2;
}

// Обучает один вариант сети, сохраняя историю и итоговые метрики
double run(const std::string& name, bool noisy, const std::string& method,
           double clip_norm, const Dataset& data, std::ofstream& history,
           std::ofstream& results) {
    torch::manual_seed(SEED);
    Classifier model(noisy);
    auto parameters = model->parameters();
    torch::optim::Adam adam(parameters,
        torch::optim::AdamOptions(LEARNING_RATE).eps(1e-8));
    AdamClip adamclip(parameters);
    const int steps_per_epoch = EPOCH_SIZE / BATCH;
    int step = 0;
    std::vector<double> first_norms;
    auto started = std::chrono::steady_clock::now();
    for (int epoch = 0; epoch < EPOCHS; ++epoch) {
        model->train();
        double loss_sum = 0;
        std::vector<double> norms;
        for (int start = 0; start < EPOCH_SIZE; start += BATCH) {
            auto ids = data.train[epoch].narrow(0, start, BATCH);
            auto [x, y] = make_batch(data, ids);
            model->zero_grad();
            auto loss = F::cross_entropy(model->forward(x), y);
            loss.backward();
            loss_sum += loss.item<double>();
            double norm = gradient_norm(parameters);
            norms.push_back(norm);
            double rate = LEARNING_RATE * 0.5 *
                (1 + std::cos(std::acos(-1.0) * step /
                              (EPOCHS * steps_per_epoch)));
            ++step;
            if (method == "adamclip") {
                adamclip.step(rate);
            } else {
                if (method == "clipnorm" && norm > clip_norm) {
                    for (auto& p : parameters) {
                        p.grad().mul_(clip_norm / (norm + 1e-12));
                    }
                }
                auto& options = static_cast<torch::optim::AdamOptions&>(
                    adam.param_groups()[0].options());
                options.lr(rate);
                adam.step();
            }
        }
        if (epoch == 0) {
            first_norms = norms;
        }
        auto metrics = evaluate(model, data, data.monitor);
        history << name << ',' << epoch + 1 << ','
                << loss_sum / steps_per_epoch << ',' << metrics.loss << ','
                << metrics.accuracy << ',' << median(norms) << '\n';
        history.flush();
        std::cout << name << " " << epoch + 1 << "/" << EPOCHS
                  << " loss=" << loss_sum / steps_per_epoch
                  << " val_acc=" << metrics.accuracy << std::endl;
    }
    auto metrics = evaluate(model, data, data.validation);
    double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    results << name << ',' << metrics.accuracy << ','
            << metrics.loss << ',' << seconds << '\n';
    results.flush();
    return median(first_norms);
}

// Проверяет шаг AdamClip и поведение NoisyDense до обучения
void verify_implementation() {
    auto variable = torch::tensor({1.0f, -1.0f},
                                  torch::requires_grad());
    AdamClip optimizer({variable}, 0.05);
    (variable * torch::tensor({2.0f, -2.0f})).sum().backward();
    optimizer.step(0.01);
    TORCH_CHECK(torch::allclose(variable, torch::tensor({0.995f, -0.995f})));

    NoisyDense layer(8, 4);
    auto x = torch::ones({2, 8});
    TORCH_CHECK(!torch::allclose(layer->forward(x), layer->forward(x)));
    layer->eval();
    TORCH_CHECK(torch::allclose(layer->forward(x), layer->forward(x)));
}

// Запускает четыре эксперимента на едином разбиении CIFAR-10-C
int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: noisynet_cifar <data directory> <results directory>\n";
        return 1;
    }
    try {
        torch::set_num_threads(4);
        torch::set_num_interop_threads(2);
        torch::manual_seed(SEED);
        verify_implementation();
        auto data = load_data(argv[1]);
        fs::create_directories(argv[2]);
        std::ofstream history(fs::path(argv[2]) / "cpp_history.csv");
        std::ofstream results(fs::path(argv[2]) / "cpp_results.csv");
        if (!history || !results) {
            throw std::runtime_error("Cannot create results files");
        }
        history << "model,epoch,train_loss,val_loss,val_accuracy,median_grad_norm\n";
        results << "model,val_accuracy,val_loss,seconds\n";
        history << std::setprecision(9);
        results << std::setprecision(9);
        run("Dense + Adam", false, "adam", 0, data, history, results);
        double clip_norm = run("Noisy Net + Adam", true, "adam", 0,
                               data, history, results);
        std::cout << "Global clip norm: " << clip_norm << std::endl;
        run("Noisy Net + Adam (clipnorm)", true, "clipnorm", clip_norm,
            data, history, results);
        run("Noisy Net + AdamClip", true, "adamclip", 0,
            data, history, results);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
