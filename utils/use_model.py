import os
import json
import numpy as np

import torch
from .input_handlers import prompt_int, prompt_int_list, prompt_pause
from .settings_menu import load_settings


def useModel():
    settings = load_settings()
    if not settings:
        print('Не найден файл settings.json')
        prompt_pause('Нажмите любую клавишу для выхода')
        return
    
    try:
        base_path = settings['path']
    except Exception:
        print('Файл settings.json поврежден: отсутствует поле path')
        prompt_pause('Нажмите любую клавишу для выхода')
        return

    if not os.path.exists(base_path):
        print("Каталог с моделями не найден")
        prompt_pause('Нажмите любую клавишу для выхода')
        return

    models = [
        name for name in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, name))
    ]

    if not models:
        print("Нет сохранённых моделей")
        prompt_pause('Нажмите любую клавишу для выхода')
        return

    print("Выберите модель:")
    for idx, name in enumerate(models, start=1):
        print(f"{idx} - {name}")

    choice = prompt_int(
        "Введите номер модели: ",
        min_value=1,
        max_value=len(models),
        error_message='Некорректный номер, попробуйте снова'
    )
    selected_model = models[choice - 1]


    model_path = os.path.join(base_path, selected_model)
    
    try:
        with open(os.path.join(model_path, 'config.json'), 'r', encoding='utf-8') as f:
            config = json.load(f)
    except Exception:
        print("Файл config.json отсутствует либо поврежден для выбранной модели")
        prompt_pause('Нажмите любую клавишу для выхода')
        return

    layers = []

    try:
        prev_size = config['input_layer']
    except Exception:
        print('Файл config.json для выбранной модели поврежден: отсутствует поле input_layer')
        prompt_pause('Нажмите любую клавишу для выхода')
        return
    
    try:
        for hidden_size in config['hidden_layers']:
            layers.append(torch.nn.Linear(prev_size, hidden_size))
            if config['activation'] == 'relu':
                layers.append(torch.nn.ReLU())
            elif config['activation'] == 'sigmoid':
                layers.append(torch.nn.Sigmoid())
            prev_size = hidden_size
    except Exception:
        print('Файл config.json для выбранной модели поврежден: отсутствует поле hidden_layers')
        prompt_pause('Нажмите любую клавишу для выхода')
        return
    
    try:
        layers.append(torch.nn.Linear(prev_size, config['output_layer']))
    except Exception:
        print('Файл config.json для выбранной модели поврежден: отсутствует поле output_layers')
        prompt_pause('Нажмите любую клавишу для выхода')
        return
    
    model = torch.nn.Sequential(*layers)
    if not _load_weights(model, os.path.join(model_path, 'weights.npz')):
        print('Файл weights.npz отсутствует для выбранной модели')
        prompt_pause('Нажмите любую клавишу для выхода')
        return

    print()
    print('='*40)
    print('Модель успешно загружена!')
    print('='*40)
    print()

    print(f"Введите входные значения ({config['input_layer']} штук через пробел):")
    args = prompt_int_list(
        '',
        exact_length=config['input_layer'],
        error_message=f"Введите ровно {config['input_layer']} целых чисел"
    )

    try:
        response = model(args)
    except Exception:
        print("Произошла ошибка при попытке использовать модель")
        prompt_pause('Нажмите любую клавишу для выхода')
        return
    
    print()
    print('-'*20)
    print(f'Получен ответ: {response}')
    print('='*40)

    print()
    prompt_pause('Нажмите любую клавишу, чтобы выйти')
    return



def _load_weights(model, weights_path):
    try:
        data = np.load(weights_path)
    except Exception:
        return False

    layer_idx = 0
    for layer in model.layers:
        if hasattr(layer, "weights"):
            layer.weights[:] = data[f"W_{layer_idx}"]
            layer.bias[:] = data[f"b_{layer_idx}"]
            layer_idx += 1

    return True