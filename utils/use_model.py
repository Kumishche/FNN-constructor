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
        prompt_pause()
        return
    
    base_path = settings['path']

    if not os.path.exists(base_path):
        print("Каталог с моделями не найден")
        prompt_pause()
        return

    models = [
        name for name in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, name))
    ]

    if not models:
        print("Нет сохранённых моделей")
        prompt_pause()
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
    
    with open(os.path.join(model_path, 'config.json'), 'r', encoding='utf-8') as f:
        config = json.load(f)

    layers = []
    prev_size = config['input_layer']
    for hidden_size in config['hidden_layers']:
        layers.append(torch.nn.Linear(prev_size, hidden_size))
        if config['activation'] == 'relu':
            layers.append(torch.nn.ReLU())
        elif config['activation'] == 'sigmoid':
            layers.append(torch.nn.Sigmoid())
        prev_size = hidden_size
    
    layers.append(torch.nn.Linear(prev_size, config['output_layer']))
    
    model = torch.nn.Sequential(*layers)
    _load_weights(model, os.path.join(model_path, 'weights.npz'))

    print('Модель успешно загружена!')
    print()

    print(f"Введите входные значения ({config['input_layer']}):")
    args = prompt_int_list(
        '',
        exact_length=config['input_layer'],
        error_message=f"Введите ровно {config['input_layer']} целых чисел"
    )

    response = model(args)
    
    print()
    print('-'*20)
    print(f'Ответ: {response}')
    print('='*40)


    prompt_pause('Нажмите любую клавишу, чтобы выйти')
    return



def _load_weights(model, weights_path):
    data = np.load(weights_path)

    layer_idx = 0
    for layer in model.layers:
        if hasattr(layer, "weights"):
            layer.weights[:] = data[f"W_{layer_idx}"]
            layer.bias[:] = data[f"b_{layer_idx}"]
            layer_idx += 1