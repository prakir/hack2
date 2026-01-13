# Corneal Ulcer Segmentation

Проект для автоматической сегментации язв роговицы на флуоресцентных изображениях глаз.

## Структура проекта

```
corneal_ulcer_segmentation/
├── src/                    # Исходный код
│   ├── models/             # Модели (UNet, MscaleUNet)
│   ├── datasets/           # Загрузчики данных
│   ├── experiments/        # Скрипты экспериментов
│   ├── run.py              # Точка входа
│   ├── train_net.py        # Логика обучения
│   └── test_net.py         # Логика тестирования
├── data/                   # Набор данных
│   ├── rawImages/          # 712 исходных изображений
│   ├── corneaLabels/       # Маски роговицы
│   └── ulcerLabels/        # 354 маски язв
├── weights/                # Обученные модели
│   └── model_best_0.pth.tar
└── requirements.txt        # Зависимости
```

## Установка

```bash
pip install -r requirements.txt
pip install git+https://github.com/deepmind/surface-distance.git
```

## Обучение модели

### Baseline UNet
```bash
cd src
python run.py --model UNet --epoch 100 --save_name ./experiments/baseline --dataroot ../data
```

### MscaleUNet + CPE (лучшая конфигурация)
```bash
cd src
python run.py --model MscaleUNet --inductive_bias distance --epoch 100 --kfold --save_name ./experiments/asf_cpe --dataroot ../data
```

## Тестирование с предобученными весами

```bash
cd src
python run.py --evaluate --model UNet --save_name ../weights --dataroot ../data
```

## Параметры

| Параметр | Описание | По умолчанию |
|----------|----------|--------------|
| `--model` | Модель (UNet, MscaleUNet) | UNet |
| `--inductive_bias` | Тип bias (distance, CSE, '') | '' |
| `--epoch` | Количество эпох | 100 |
| `--batch_size` | Размер батча | 16 |
| `--lr` | Learning rate | 1e-3 |
| `--kfold` | 5-fold cross-validation | False |
| `--evaluate` | Только тестирование | False |
| `--dataroot` | Путь к данным | .. |

## Метрики

- **DSC (Dice Similarity Coefficient)** - основная метрика
- **HD (Hausdorff Distance)** - расстояние между границами
- **JI (Jaccard Index)** - IoU

## Результаты

Baseline UNet (10 эпох):
- Average DSC: 0.478
- Average HD: 90.56

Ожидаемые результаты (100 эпох, MscaleUNet+CPE):
- Average DSC: ~0.85

## Ссылки

- [SUSTech-SYSU Dataset Paper](https://www.nature.com/articles/s41597-020-0360-7)
- [ASF+CPE Method Paper](https://link.springer.com/chapter/10.1007/978-3-030-87000-3_2)
