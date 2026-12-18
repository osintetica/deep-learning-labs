#include <torch/torch.h>
#include <ATen/CPUGeneratorImpl.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using Indices = std::vector<int64_t>;
using Clock = std::chrono::steady_clock;

constexpr int N_FEATURES = 11;
constexpr int K = 5;
constexpr int SEED = 42;
constexpr int HIDDEN = 64;
constexpr int BATCH_SIZE = 128;
constexpr int EVAL_EVERY = 5;
constexpr double LEARNING_RATE = 0.001;
constexpr double ETA = 0.01;

struct Dataset {
    torch::Tensor x;
    torch::Tensor y;
    std::vector<double> quality;
    std::vector<int> groups;
};

struct Fold {
    Indices train;
    Indices test;
    Indices inner_train;
    Indices inner_val;
};

struct PreparedFold {
    torch::Tensor x_train, y_train, x_eval, y_eval;
    double target_mean, target_scale;
};

struct ValidationPoint {
    int epoch;
    double rmse;
};

struct TrainingResult {
    torch::nn::Sequential model;
    std::vector<ValidationPoint> history;
    double seconds;
};

struct Choice {
    std::string method;
    double rho;
    int epochs;
    double val_rmse;
};

struct Metrics {
    double rmse, mae, r2;
};

// Разбивает строку по заданному разделителю
std::vector<std::string> split_line(const std::string& line, char separator) {
    std::istringstream input(line);
    std::vector<std::string> fields;
    std::string field;
    while (std::getline(input, field, separator)) {
        fields.push_back(field);
    }
    return fields;
}

// Читает признаки, оценки качества и определяет группы дубликатов
Dataset read_dataset(const fs::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open the Wine Quality dataset");
    }
    std::string line;
    if (!std::getline(input, line) || split_line(line, ';').size() != 12) {
        throw std::runtime_error("Unexpected header in the dataset");
    }

    std::vector<float> features, targets;
    std::vector<int> groups;
    std::vector<double> quality;
    std::map<std::array<double, N_FEATURES>, int> unique_features;

    while (std::getline(input, line)) {
        if (line.empty()) {
            continue;
        }
        const auto fields = split_line(line, ';');
        if (fields.size() != N_FEATURES + 1) {
            throw std::runtime_error("Unexpected number of columns");
        }

        std::array<double, N_FEATURES> row{};
        for (int j = 0; j < N_FEATURES; ++j) {
            row[j] = std::stod(fields[j]);
            if (!std::isfinite(row[j])) {
                throw std::runtime_error("Invalid feature value");
            }
            features.push_back(static_cast<float>(row[j]));
        }
        const double target = std::stod(fields[N_FEATURES]);
        if (!std::isfinite(target)) {
            throw std::runtime_error("Invalid quality value");
        }
        targets.push_back(static_cast<float>(target));
        quality.push_back(target);

        // Совпадающие признаки должны оставаться в одной группе
        const auto [it, inserted] = unique_features.emplace(
            row, static_cast<int>(unique_features.size()));
        groups.push_back(it->second);
    }

    if (targets.empty()) {
        throw std::runtime_error("The dataset is empty");
    }
    const auto n = static_cast<int64_t>(targets.size());
    return {
        torch::tensor(features).reshape({n, N_FEATURES}),
        torch::tensor(targets).reshape({n, 1}),
        std::move(quality),
        std::move(groups),
    };
}

// Формирует последовательность индексов всех образцов
Indices all_indices(size_t count) {
    Indices result(count);
    std::iota(result.begin(), result.end(), int64_t{0});
    return result;
}

// Формирует блоки с учётом групп дубликатов и оценок качества
std::vector<Indices> kfold_split(
    const Dataset& data, const Indices& domain, int seed) {
    std::map<int, Indices> groups;
    for (auto index : domain) {
        groups[data.groups[index]].push_back(index);
    }
    if (groups.size() < K) {
        throw std::runtime_error("Too few groups for K-fold");
    }

    std::map<double, std::vector<Indices>> strata;
    for (auto& [id, indices] : groups) {
        double sum = 0;
        for (auto index : indices) {
            sum += data.quality[index];
        }
        strata[sum / indices.size()].push_back(std::move(indices));
    }

    std::mt19937 rng(seed);
    std::vector<Indices> folds(K);
    for (auto& [quality, stratum] : strata) {
        std::shuffle(stratum.begin(), stratum.end(), rng);
        std::stable_sort(stratum.begin(), stratum.end(),
            [](const Indices& a, const Indices& b) {
                return a.size() > b.size();
            });
        std::array<size_t, K> quality_sizes{};

        for (const auto& group : stratum) {
            size_t best_quality = *std::min_element(
                quality_sizes.begin(), quality_sizes.end());
            size_t best_size = domain.size();
            std::vector<int> candidates;
            for (int fold = 0; fold < K; ++fold) {
                if (quality_sizes[fold] != best_quality) {
                    continue;
                }
                if (folds[fold].size() < best_size) {
                    candidates.clear();
                    best_size = folds[fold].size();
                }
                if (folds[fold].size() == best_size) {
                    candidates.push_back(fold);
                }
            }
            std::uniform_int_distribution<size_t> choose(
                0, candidates.size() - 1);
            int fold = candidates[choose(rng)];
            folds[fold].insert(
                folds[fold].end(), group.begin(), group.end());
            quality_sizes[fold] += group.size();
        }
    }
    for (auto& fold : folds) {
        std::sort(fold.begin(), fold.end());
    }
    return folds;
}

// Объединяет индексы всех блоков, кроме исключённого
Indices complement(const std::vector<Indices>& folds, int excluded) {
    Indices result;
    for (int fold = 0; fold < K; ++fold) {
        if (fold != excluded) {
            result.insert(
                result.end(), folds[fold].begin(), folds[fold].end());
        }
    }
    std::sort(result.begin(), result.end());
    return result;
}

// Формирует внешнее и внутреннее разбиения для кросс-валидации
std::vector<Fold> make_plan(const Dataset& data) {
    auto outer = kfold_split(data, all_indices(data.groups.size()), SEED);
    std::vector<Fold> plan;
    for (int f = 0; f < K; ++f) {
        auto train = complement(outer, f);
        auto inner = kfold_split(data, train, SEED + f + 1);
        auto inner_train = complement(inner, 0);
        plan.push_back({
            std::move(train), outer[f], std::move(inner_train), inner[0]
        });
    }
    return plan;
}

// Загружает общее разбиение Python и C++ из CSV
std::vector<Fold> read_plan(const fs::path& path, size_t count) {
    std::ifstream input(path);
    std::string line;
    if (!input || !std::getline(input, line)
        || line != "outer_fold,inner_val_1,inner_val_2,inner_val_3,inner_val_4,inner_val_5") {
        throw std::runtime_error("Unexpected split-plan header");
    }

    std::vector<Fold> plan(K);
    size_t index = 0;
    while (std::getline(input, line)) {
        auto fields = split_line(line, ',');
        if (fields.size() != K + 1 || index >= count) {
            throw std::runtime_error("Invalid split-plan row");
        }
        int outer = std::stoi(fields[0]) - 1;
        if (outer < 0 || outer >= K) {
            throw std::runtime_error("Invalid outer fold");
        }
        for (int f = 0; f < K; ++f) {
            int val = std::stoi(fields[f + 1]);
            if ((val != 0 && val != 1) || (val == 1 && f == outer)) {
                throw std::runtime_error("Invalid inner validation flag");
            }
            auto& fold = plan[f];
            if (f == outer) {
                fold.test.push_back(index);
            } else {
                fold.train.push_back(index);
                (val ? fold.inner_val : fold.inner_train).push_back(index);
            }
        }
        ++index;
    }
    if (index != count) {
        throw std::runtime_error("Split plan has a different row count");
    }
    return plan;
}

// Проверяет полноту и отсутствие пересечения групп в двух выборках
void check_partition(const Dataset& data, const Indices& domain,
                     const Indices& first, const Indices& second) {
    if (first.empty() || second.empty()
        || first.size() + second.size() != domain.size()) {
        throw std::runtime_error("Invalid sizes of train/validation blocks");
    }
    std::vector<int> membership(data.groups.size(), 0);
    for (auto i : domain) {
        membership.at(i) = -1;
    }
    std::map<int, int> group_roles;
    auto mark = [&](const Indices& indices, int role) {
        for (auto i : indices) {
            if (membership.at(i) != -1) {
                throw std::runtime_error("Overlapping split indices");
            }
            membership[i] = role;
            const auto [it, inserted] = group_roles.emplace(
                data.groups[i], role);
            if (it->second != role) {
                throw std::runtime_error("Duplicate group leaks across split");
            }
        }
    };
    mark(first, 1);
    mark(second, 2);
}

// Проверяет все внешние и внутренние блоки кросс-валидации
void check_plan(const Dataset& data, const std::vector<Fold>& plan) {
    if (plan.size() != K) {
        throw std::runtime_error("Expected five folds");
    }
    auto all = all_indices(data.groups.size());
    std::vector<int> test_count(all.size(), 0);
    for (const auto& fold : plan) {
        check_partition(data, all, fold.train, fold.test);
        check_partition(data, fold.train, fold.inner_train, fold.inner_val);
        for (auto index : fold.test) {
            ++test_count.at(index);
        }
    }
    if (!std::all_of(test_count.begin(), test_count.end(),
        [](int count) { return count == 1; })) {
        throw std::runtime_error("Every row must be tested exactly once");
    }
}

// Выбирает строки тензора по заданным индексам
torch::Tensor take_rows(const torch::Tensor& data, const Indices& indices) {
    return data.index_select(0, torch::tensor(indices, torch::kLong));
}

// Стандартизирует данные по статистикам обучающей части
PreparedFold prepare_fold(const Dataset& data, const Indices& train,
                          const Indices& eval) {
    auto x = take_rows(data.x, train);
    auto y = take_rows(data.y, train);

    // Статистики стандартизации вычисляются только по обучению
    auto x64 = x.to(torch::kFloat64);
    auto mean = x64.mean(0);
    auto scale = x64.std(0, false);
    scale = torch::where(scale > 0, scale, torch::ones_like(scale));
    auto y64 = y.to(torch::kFloat64);
    double y_mean = y64.mean().item<double>();
    double y_scale = y64.std(false).item<double>();
    if (y_scale == 0) {
        y_scale = 1;
    }
    // Как в StandardScaler, после центрирования float32 сохраняется
    auto scale_x = [&](const torch::Tensor& values) {
        return ((values.to(torch::kFloat64) - mean).to(torch::kFloat32)
                .to(torch::kFloat64) / scale).to(torch::kFloat32);
    };
    auto scale_y = [&](const torch::Tensor& values) {
        return ((values.to(torch::kFloat64) - y_mean).to(torch::kFloat32)
                .to(torch::kFloat64) / y_scale).to(torch::kFloat32);
    };
    return {
        scale_x(x), scale_y(y),
        scale_x(take_rows(data.x, eval)),
        scale_y(take_rows(data.y, eval)),
        y_mean, y_scale
    };
}

// Создаёт регрессионную сеть с двумя скрытыми слоями
torch::nn::Sequential make_model() {
    // Последовательное создание слоёв сохраняет порядок инициализации Python
    torch::nn::Sequential model;
    model->push_back(torch::nn::Linear(N_FEATURES, HIDDEN));
    model->push_back(torch::nn::ReLU());
    model->push_back(torch::nn::Linear(HIDDEN, HIDDEN));
    model->push_back(torch::nn::ReLU());
    model->push_back(torch::nn::Linear(HIDDEN, 1));
    return model;
}

// Реализует SAM и ASAM на основе оптимизатора Adam
class SAM {
public:
    // Задаёт параметры оптимизатора и радиус возмущения
    SAM(std::vector<torch::Tensor> parameters, double rho, bool adaptive)
        : parameters_(std::move(parameters)),
          base_(parameters_, torch::optim::AdamOptions(LEARNING_RATE)),
          rho_(rho), adaptive_(adaptive) {
        if (rho < 0) {
            throw std::runtime_error("rho must be nonnegative");
        }
    }

    // Очищает градиенты параметров
    void zero_grad() {
        base_.zero_grad();
    }

    // Выполняет обычный шаг Adam
    void step() {
        base_.step();
    }

    // Смещает веса в сторону возрастания функции потерь
    void first_step() {
        torch::NoGradGuard guard;
        std::vector<torch::Tensor> parameters, scales, norms;
        for (auto& p : parameters_) {
            if (p.grad().defined()) {
                parameters.push_back(p);
                auto scale = adaptive_ ? p.abs() + ETA : torch::ones_like(p);
                scales.push_back(scale);
                norms.push_back((scale * p.grad()).norm(2));
            }
        }
        auto factor = rho_ / (torch::stack(norms).norm(2) + 1e-12);

        // Сохраняем исходные параметры, затем смещаем веса на epsilon
        for (size_t i = 0; i < parameters.size(); ++i) {
            auto& p = parameters[i];
            saved_.emplace_back(p, p.clone());
            p.add_(scales[i].square() * p.grad() * factor);
        }
        zero_grad();
    }

    // Восстанавливает веса и обновляет их по второму градиенту
    void second_step() {
        torch::NoGradGuard guard;
        // Второй градиент применяется к исходным весам
        for (auto& [parameter, old_value] : saved_) {
            parameter.copy_(old_value);
        }
        saved_.clear();
        step();
        zero_grad();
    }

private:
    std::vector<torch::Tensor> parameters_;
    torch::optim::Adam base_;
    double rho_;
    bool adaptive_;
    std::vector<std::pair<torch::Tensor, torch::Tensor>> saved_;
};

// Проверяет совпадение шага SAM с Adam при нулевом радиусе
void check_sam() {
    torch::manual_seed(SEED);
    auto first = make_model();
    torch::manual_seed(SEED);
    auto second = make_model();
    auto x = torch::randn({16, N_FEATURES});
    auto y = torch::randn({16, 1});
    torch::optim::Adam adam(first->parameters(),
        torch::optim::AdamOptions(LEARNING_RATE));
    SAM sam(second->parameters(), 0, false);

    adam.zero_grad();
    torch::mse_loss(first->forward(x), y).backward();
    adam.step();
    sam.zero_grad();
    torch::mse_loss(second->forward(x), y).backward();
    sam.first_step();
    torch::mse_loss(second->forward(x), y).backward();
    sam.second_step();

    auto a = first->parameters();
    auto b = second->parameters();
    for (size_t i = 0; i < a.size(); ++i) {
        if (!torch::allclose(a[i], b[i])) {
            throw std::runtime_error("SAM(rho=0) differs from Adam");
        }
    }
}

// Обучает сеть и сохраняет историю внутренней валидации
TrainingResult train_model(const PreparedFold& data, const std::string& method,
                           double rho, int epochs, int seed, bool validate) {
    torch::manual_seed(seed);
    auto model = make_model();
    SAM optimizer(model->parameters(), rho, method == "ASAM");
    auto generator = at::detail::createCPUGenerator(seed);
    std::vector<ValidationPoint> history;
    auto start = Clock::now();

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        model->train();
        auto order = torch::randperm(data.x_train.size(0), generator);

        for (const auto& batch : order.split(BATCH_SIZE)) {
            auto x = data.x_train.index_select(0, batch);
            auto y = data.y_train.index_select(0, batch);
            optimizer.zero_grad();
            torch::mse_loss(model->forward(x), y).backward();
            if (method == "Adam") {
                optimizer.step();
            } else {
                optimizer.first_step();
                torch::mse_loss(model->forward(x), y).backward();
                optimizer.second_step();
            }
        }

        if (validate && (epoch % EVAL_EVERY == 0 || epoch == epochs)) {
            model->eval();
            torch::NoGradGuard guard;
            double rmse = torch::mse_loss(
                model->forward(data.x_eval), data.y_eval).sqrt().item<double>();
            history.push_back({epoch, rmse * data.target_scale});
        }
    }
    model->eval();
    double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    return {model, std::move(history), elapsed};
}

// Вычисляет RMSE, MAE и R² в исходной шкале quality
Metrics evaluate(torch::nn::Sequential& model, const torch::Tensor& x,
                 const torch::Tensor& target, const PreparedFold& data) {
    torch::NoGradGuard guard;
    auto prediction = model->forward(x) * data.target_scale + data.target_mean;
    auto error = prediction.to(torch::kFloat64) - target.to(torch::kFloat64);
    auto squared = error.square();
    double residual = squared.sum().item<double>();
    auto centered = target.to(torch::kFloat64) - target.to(torch::kFloat64).mean();
    return {
        std::sqrt(squared.mean().item<double>()),
        error.abs().mean().item<double>(),
        1.0 - residual / centered.square().sum().item<double>()
    };
}

// Подбирает параметры и оценивает модели на внешних тестовых блоках
void run_experiment(const Dataset& data, const std::vector<Fold>& plan,
                    int max_epochs, const fs::path& output) {
    fs::create_directories(output);
    std::ofstream tuning(output / "tuning.csv");
    std::ofstream results(output / "results.csv");
    if (!tuning || !results) {
        throw std::runtime_error("Cannot open result files");
    }
    tuning << "fold,method,rho,epochs,val_rmse\n" << std::setprecision(10);
    results << "fold,method,rho,epochs,rmse,mae,r2,train_rmse,seconds_per_epoch\n"
            << std::setprecision(10);

    const std::vector<std::pair<std::string, std::vector<double>>> grid = {
        {"Adam", {0.0}},
        {"SAM", {0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0}},
        {"ASAM", {0.1, 0.5, 1.0, 2.0, 5.0, 10.0}}
    };

    for (int f = 0; f < K; ++f) {
        const auto& fold = plan[f];
        auto start = Clock::now();
        auto inner = prepare_fold(data, fold.inner_train, fold.inner_val);
        std::vector<Choice> selected;
        for (const auto& [method, radii] : grid) {
            std::vector<Choice> choices;
            for (double rho : radii) {
                auto run = train_model(
                    inner, method, rho, max_epochs, SEED + f + 1, true);
                auto best = std::min_element(
                    run.history.begin(), run.history.end(),
                    [](const auto& a, const auto& b) { return a.rmse < b.rmse; });
                if (!std::isfinite(best->rmse)) {
                    throw std::runtime_error("Non-finite validation loss");
                }
                choices.push_back({method, rho, best->epoch, best->rmse});
                tuning << f + 1 << ',' << method << ',' << rho << ','
                       << best->epoch << ',' << best->rmse << '\n';
            }
            selected.push_back(*std::min_element(choices.begin(), choices.end(),
                [](const Choice& a, const Choice& b) {
                    return a.val_rmse < b.val_rmse;
                }));
        }
        tuning.flush();

        // Параметры уже выбраны. Тестовые данные используются один раз
        auto outer = prepare_fold(data, fold.train, fold.test);
        auto y_test = take_rows(data.y, fold.test);
        auto y_train = take_rows(data.y, fold.train);
        for (const auto& choice : selected) {
            auto run = train_model(outer, choice.method, choice.rho,
                choice.epochs, SEED + f + 1, false);
            auto test = evaluate(run.model, outer.x_eval, y_test, outer);
            auto train = evaluate(run.model, outer.x_train, y_train, outer);
            results << f + 1 << ',' << choice.method << ',' << choice.rho << ','
                    << choice.epochs << ',' << test.rmse << ',' << test.mae << ','
                    << test.r2 << ',' << train.rmse << ','
                    << run.seconds / choice.epochs << '\n';
        }
        results.flush();
        std::cout << "Fold " << f + 1 << "/" << K << ": "
                  << std::fixed << std::setprecision(1)
                  << std::chrono::duration<double>(Clock::now() - start).count()
                  << " s" << std::endl;
    }
}

// Запускает эксперимент с заданными данными и параметрами
int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: wine_cv DATA.csv [--folds FILE.csv] "
                  << "[--epochs N] [--out DIR]\n";
        return 1;
    }

    try {
        fs::path folds_path, output = "runs/cpp";
        int max_epochs = 100;
        for (int i = 2; i < argc; ++i) {
            std::string option = argv[i];
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing option value");
            }
            std::string value = argv[++i];
            if (option == "--folds") {
                folds_path = value;
            } else if (option == "--epochs") {
                max_epochs = std::stoi(value);
            } else if (option == "--out") {
                output = value;
            } else {
                throw std::runtime_error("Unknown option: " + option);
            }
        }
        if (max_epochs < 1) {
            throw std::runtime_error("Number of epochs must be positive");
        }

        torch::set_num_threads(1);
        auto data = read_dataset(argv[1]);
        auto plan = make_plan(data);
        check_plan(data, plan);
        std::cout << "Independent C++ K-fold: OK\n";
        if (!folds_path.empty()) {
            plan = read_plan(folds_path, data.groups.size());
            check_plan(data, plan);
            std::cout << "Shared Python/C++ split plan: OK\n";
        }
        check_sam();
        std::cout << "SAM(rho=0): OK\n" << std::flush;
        run_experiment(data, plan, max_epochs, output);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
