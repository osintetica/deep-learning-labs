# Методы глубокого машинного обучения

Лабораторные работы студента группы ИУ6-54Б Гайсина М.В.

| Работа | Python | C++ | Основная задача |
|---|---|---|---|
| [ЛР1](Lab_1/README.md) | [Ноутбук](Lab_1/lab1_yolo.ipynb) | [Ноутбук](Lab_1/lab1_cpp.ipynb) | Ускорение детектора YOLO |
| [ЛР2](Lab_2/README.md) | [Ноутбук](Lab_2/lab2_wine_kfold_sam_asam.ipynb) | [Ноутбук](Lab_2/lab2_cpp.ipynb) | 5-блочная кросс-валидация и сравнение оптимизаторов |
| [ЛР3](Lab_3/README.md) | [Ноутбук](Lab_3/lab3_noisynet_cifar10c.ipynb) | [Ноутбук](Lab_3/lab3_cpp.ipynb) | Noisy Net на CIFAR-10-C |
| [ЛР4](Lab_4/README.md) | [Ноутбук](Lab_4/lab4_vae_celeba_compression.ipynb) | [Ноутбук](Lab_4/lab4_cpp.ipynb) | Сжатие изображений с помощью VAE |

Условия заданий приведены в лекциях по курсу «Методы глубокого машинного обучения» (слайды 4-7). При подготовке решений использованы учебное пособие Кудрявцева Сергея Александровича и примеры кода из материалов курса.

## Запуск после скачивания репозитория

Ноутбуки сохранены с результатами выполнения, таблицами, графиками и выводами. Использовался Python 3.14. В Windows в корне скачанного репозитория выполните команды PowerShell для создания окружения и установки зависимостей.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name dml-labs --display-name "Python (DML labs)"
.\.venv\Scripts\python.exe -m jupyterlab
```

Для NVIDIA GPU вместо CPU-сборки установите соответствующую версию PyTorch и torchvision по [официальной инструкции](https://pytorch.org/get-started/previous-versions/). Все четыре работы поддерживают CPU. Файлы `requirements.txt` расположены также в отдельных папках лабораторных работ. В Linux используются `python3 -m venv .venv` и `.venv/bin/python`.

Откройте нужный ноутбук в ядре `Python (DML labs)`, выполните Python-часть, затем C++-часть. При первом запуске ЛР3 и ЛР4 данные автоматически загружаются из CIFAR-10-C и CelebA. Нужен доступ к интернету. На CPU обучение VAE занимает больше времени, сохранённые модели и результаты доступны в репозитории.

## Установка зависимостей C++

В Windows x64 установите CMake и Visual Studio или Visual Studio Build Tools с компонентами C++ (Desktop development with C++). В корне репозитория выполните команду, которая скачает и распакует CPU-версии OpenCV, ONNX Runtime и LibTorch в папку `.sdk/`.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_cpp.ps1
```

Только для ЛР1 можно добавить к команде параметр `-Component lab1`, для ЛР2-4 - `-Component libtorch`. Ноутбуки находят SDK в `.sdk/` автоматически. На других системах требуется установить соответствующие пакеты вручную ([OpenCV](https://github.com/opencv/opencv/releases), [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases), [LibTorch](https://docs.pytorch.org/cppdocs/installing.html)) и указать пути в переменных окружения `OpenCV_DIR`, `ONNXRUNTIME_DIR` и `LIBTORCH_DIR`.

## Файлы данных

В `models/` находятся сохранённые модели ЛР1 и ЛР4, в `runs/` - результаты экспериментов. Видео для ЛР1 и таблица Wine Quality для ЛР2 входят в репозиторий. Большие локальные кэши CIFAR-10-C и CelebA исключены через `.gitignore` и создаются при запуске ноутбуков, поскольку [GitHub ограничивает размер обычного Git-файла 100 МиБ](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github). Туда же внесены локальное окружение, SDK и материалы курса, библиографические ссылки на которые приведены в ноутбуках.
