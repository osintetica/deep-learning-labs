#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <onnxruntime_cxx_api.h>

using Clock = std::chrono::steady_clock;

constexpr float CONF = 0.25f;
constexpr float IOU = 0.45f;
constexpr int THREADS = 4;

const std::array<const char*, 80> COCO = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
};

struct Detection {
    cv::Rect2d box;
    float score;
    int cls;
};

// Возвращает прошедшее время в миллисекундах
double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Модель принимает исходный кадр BGR uint8 фиксированного размера
class Yolo {
public:
    // Создаёт сессию ONNX Runtime и проверяет формат входа модели
    Yolo(const std::filesystem::path& model, const std::string& device)
        : env_(ORT_LOGGING_LEVEL_WARNING, "lab1"), session_(nullptr) {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(THREADS);
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        // Выбор провайдера выполнения ONNX Runtime
        const auto providers = Ort::GetAvailableProviders();
        const auto available = [&](const std::string& provider) {
            return std::find(providers.begin(), providers.end(), provider) != providers.end();
        };
        if (device == "trt") {
            if (!available("TensorrtExecutionProvider"))
                throw std::runtime_error("TensorRT execution provider is unavailable");
            OrtTensorRTProviderOptions trt{};
            options.AppendExecutionProvider_TensorRT(trt);
        }
        if (device == "cuda" || device == "trt") {
            if (!available("CUDAExecutionProvider"))
                throw std::runtime_error("CUDA execution provider is unavailable");
            OrtCUDAProviderOptions cuda{};
            options.AppendExecutionProvider_CUDA(cuda);
        } else if (device != "cpu") {
            throw std::runtime_error("Device must be cpu, cuda or trt");
        }

        session_ = Ort::Session(env_, model.c_str(), options);
        if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1)
            throw std::runtime_error("Expected a single-input, single-output YOLO model");
        // Размер и тип входа берутся непосредственно из ONNX-модели
        const auto input_type = session_.GetInputTypeInfo(0);
        const auto input = input_type.GetTensorTypeAndShapeInfo();
        shape_ = input.GetShape();
        if (input.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 ||
            shape_.size() != 4 || shape_[0] != 1 || shape_[1] <= 0 || shape_[2] <= 0 || shape_[3] != 3)
            throw std::runtime_error("Expected fixed uint8 input [1,H,W,3]");
        Ort::AllocatorWithDefaultOptions allocator;
        input_name_ = session_.GetInputNameAllocated(0, allocator).get();
        output_name_ = session_.GetOutputNameAllocated(0, allocator).get();
    }

    // Выполняет инференс исходного кадра
    Ort::Value infer(const cv::Mat& frame) {
        if (frame.rows != shape_[1] || frame.cols != shape_[2] || frame.type() != CV_8UC3)
            throw std::runtime_error("Frame size/type differs from the exported model input");
        // Передаём пиксели кадра в ONNX Runtime без внешнего сжатия
        cv::Mat contiguous = frame.isContinuous() ? frame : frame.clone();
        const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto input = Ort::Value::CreateTensor<std::uint8_t>(memory, contiguous.data,
            contiguous.total() * contiguous.elemSize(), shape_.data(), shape_.size());
        const char* inputs[] = {input_name_.c_str()};
        const char* outputs[] = {output_name_.c_str()};
        auto values = session_.Run(Ort::RunOptions{nullptr}, inputs, &input, 1, outputs, 1);
        return std::move(values.front());
    }

private:
    Ort::Env env_;
    Ort::Session session_;
    std::vector<int64_t> shape_;
    std::string input_name_, output_name_;
};

// Применяет NMS и возвращает обнаруженные объекты
// Выход YOLO11 имеет форму [1, 84, N]: координаты и оценки 80 классов
// Координаты уже приведены к размеру исходного кадра внутри модели
std::vector<Detection> postprocess(const Ort::Value& output, cv::Size frame_size) {
    const auto info = output.GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        shape.size() != 3 || shape[0] != 1 || shape[1] != 84 || shape[2] <= 0)
        throw std::runtime_error("Expected float32 YOLO11 output [1,84,N]");
    const auto n = static_cast<std::size_t>(shape[2]);
    const float* p = output.GetTensorData<float>();
    std::map<int, std::vector<Detection>> by_class;
    for (std::size_t i = 0; i < n; ++i) {
        // Для каждой рамки выбираем класс с максимальной оценкой
        int cls = 0;
        for (int c = 1; c < 80; ++c)
            if (p[(4 + c) * n + i] > p[(4 + cls) * n + i]) cls = c;
        const float score = p[(4 + cls) * n + i];
        if (score <= CONF) continue;
        const double w = p[2 * n + i], h = p[3 * n + i];
        if (w <= 0 || h <= 0) continue;
        by_class[cls].push_back({{p[i] - w / 2, p[n + i] - h / 2, w, h}, score, cls});
    }

    std::vector<Detection> result;
    const cv::Rect2d bounds(0, 0, frame_size.width, frame_size.height);
    // Удаляем пересекающиеся рамки отдельно для каждого класса
    for (const auto& [cls, candidates] : by_class) {
        std::vector<cv::Rect2d> boxes;
        std::vector<float> scores;
        for (const auto& d : candidates) {
            boxes.push_back(d.box);
            scores.push_back(d.score);
        }
        std::vector<int> keep;
        cv::dnn::NMSBoxes(boxes, scores, CONF, IOU, keep);
        for (int i : keep) {
            const auto clipped = boxes[i] & bounds;
            if (clipped.area() > 0) result.push_back({clipped, scores[i], cls});
        }
    }
    return result;
}

// Наносит рамки и подписи классов на кадр
void draw(cv::Mat& frame, const std::vector<Detection>& detections) {
    for (const auto& d : detections) {
        const cv::Scalar color(40, 220, 40);
        cv::rectangle(frame, d.box, color, 2);
        const std::string name = COCO.at(d.cls);
        const std::string label = name + " " + cv::format("%.2f", d.score);
        cv::putText(frame, label, {static_cast<int>(d.box.x), std::max(16, static_cast<int>(d.box.y) - 5)},
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, color, 2);
    }
}

// Обрабатывает видео выбранной моделью и выводит статистику
int main(int argc, char** argv) {
    if (argc < 4 || argc > 6) {
        std::cerr << "Usage: yolo_video MODEL.onnx VIDEO OUTPUT.mp4 [max_frames=120] [cpu|cuda|trt]\n";
        return 1;
    }
    try {
        const int max_frames = argc >= 5 ? std::stoi(argv[4]) : 120;
        const std::string device = argc == 6 ? argv[5] : "cpu";
        if (max_frames < 0) throw std::runtime_error("max_frames must be nonnegative");
        Yolo yolo(argv[1], device);
        cv::VideoCapture video(argv[2]);
        cv::Mat frame;
        if (!video.isOpened() || !video.read(frame)) throw std::runtime_error("Cannot read input video");
        const double input_fps = video.get(cv::CAP_PROP_FPS);
        if (input_fps <= 0) throw std::runtime_error("Invalid input frame rate");
        const bool write_video = std::string(argv[3]) != "-";
        cv::VideoWriter writer;
        if (write_video) {
            writer.open(argv[3], cv::VideoWriter::fourcc('m','p','4','v'), input_fps, frame.size());
            if (!writer.isOpened()) throw std::runtime_error("Cannot open output video");
        }

        // Время прогрева, чтения кадров и записи видео не входит в замеры
        for (int i = 0; i < 10; ++i) yolo.infer(frame);
        double inference_ms = 0, post_ms = 0;
        int frames = 0, objects = 0;
        do {
            auto start = Clock::now();
            auto output = yolo.infer(frame);
            inference_ms += elapsed_ms(start);
            start = Clock::now();
            const auto detections = postprocess(output, frame.size());
            post_ms += elapsed_ms(start);
            objects += static_cast<int>(detections.size());
            if (write_video) {
                draw(frame, detections);
                writer.write(frame);
            }
            ++frames;
        } while ((max_frames == 0 || frames < max_frames) && video.read(frame));

        std::cout << std::fixed << std::setprecision(4)
                  << "{\"device\":\"" << device << "\",\"frames\":" << frames
                  << ",\"inference_ms\":" << inference_ms / frames
                  << ",\"post_ms\":" << post_ms / frames
                  << ",\"fps\":" << 1000.0 * frames / (inference_ms + post_ms)
                  << ",\"objects_per_frame\":" << static_cast<double>(objects) / frames << "}\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
