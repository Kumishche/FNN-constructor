import os
import json
import numpy as np

import torch
from .settings_menu import load_settings


def useModel():
    settings = load_settings()
    if not settings:
        print('Не найден файл settings.json')
        input()
        return
    
    base_path = settings['path']

    if not os.path.exists(base_path):
        print("Каталог с моделями не найден")
        input()
        return

    models = [
        name for name in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, name))
    ]

    if not models:
        print("Нет сохранённых моделей")
        input()
        return

    print("Выберите модель:")
    for idx, name in enumerate(models, start=1):
        print(f"{idx} - {name}")

    while True:
        try:
            choice = int(input("Введите номер модели: "))
            if 1 <= choice <= len(models):
                selected_model = models[choice - 1]
                break
            else:
                print("Некорректный номер, попробуйте снова")
        except Exception:
            print("Некорректный номер, попробуйте снова")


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

    print(f'Введите входные значения ({config['input_layer']}):')
    args = list(map(int, input().split()))

    response = model(args)
    
    print()
    print('-'*20)
    print(f'Ответ: {response}')
    print('='*40)


    input('Нажмите любую клавишу, чтобы выйти')
    return



def _load_weights(model, weights_path):
    data = np.load(weights_path)

    layer_idx = 0
    for layer in model.layers:
        if hasattr(layer, "weights"):
            layer.weights[:] = data[f"W_{layer_idx}"]
            layer.bias[:] = data[f"b_{layer_idx}"]
            layer_idx += 1