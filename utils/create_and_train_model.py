import torch
import json
import os
import numpy as np

from .dataset_generation import generate_dataset
from .input_handlers import (
    prompt_choice,
    prompt_int,
    prompt_int_list,
    prompt_non_empty,
    prompt_optional_int,
    prompt_pause,
)
from .settings_menu import load_settings

def createAndTrainModel():
    os.system('cls' if os.name == 'nt' else 'clear')
    print('-'*20)

    input_size = prompt_int('input size: ', min_value=1)
    hidden_layers = prompt_int_list('hidden layers (через пробел): ')
    output_size = prompt_int('output size: ', min_value=1)
    activation_choice = prompt_choice(
        'activation (1 - relu, 2 - sigmoid): ',
        {'1': 'relu', '2': 'sigmoid'}
    )
    activation_name = {'1': 'relu', '2': 'sigmoid'}[activation_choice]

    seed = prompt_optional_int('seed (Enter, чтобы пропустить): ')
    print('-'*20)
    print()

    layers = []
    prev_size = input_size

    if seed is not None:
        np.random.seed(seed)
    else:
        np.random.seed(52)
    
    try:
        for hidden_size in hidden_layers:
            layers.append(torch.nn.Linear(prev_size, hidden_size))
            if activation_name == 'relu':
                layers.append(torch.nn.ReLU())
            elif activation_name == 'sigmoid':
                layers.append(torch.nn.Sigmoid())
            prev_size = hidden_size
        
        layers.append(torch.nn.Linear(prev_size, output_size))
        
        model = torch.nn.Sequential(*layers)
    except Exception:
        print("Произошла ошибка при создании модели")
        prompt_pause('Нажмите любую клавишу для выхода')
        return

    print()
    print('*'*40)
    print("* Модель успешно создана! *")
    print('*'*40)

    print()
    name = prompt_non_empty('Укажите название модели: ')

    config = {
        'input_layer': input_size,
        'hidden_layers': hidden_layers,
        'output_layer': output_size,
        'activation': activation_name,
        'seed': seed
    }
    settings = load_settings()
    if not settings:
        print('Ошибка при чтении файла settings.json')
        prompt_pause('Нажмите любую клавишу для выхода')
        return
    
    try:
        path = os.path.join(settings['path'], name)
    except Exception:
        print("Файл settings.json поврежден: отсутствует поле path")
        prompt_pause('Нажмите любую клавишу для выхода')
        return
    
    try:
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, 'config.json'), 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        _save_weights(model, os.path.join(path, 'weights.npz'))
    except Exception:
        print("Не удалось сохранить созданную модель")
        prompt_pause('Нажмите любую клавишу для выхода')
        return

    print()
    print('*'*40)
    print('* Модель успешно сохранена! *')
    print('*'*40)


    print()
    print('-'*20)
    print('Хотите сразу обучить модель?')
    print('1 - Да')
    print('2 - Нет')
    if prompt_choice('', {'1', '2'}) == '2':
        return

    try:
        X_train, y_train, X_test, y_test = generate_dataset(
            features=input_size,
            n_samples=50000,
            test_ratio=0.2,
            noise_std=0.001
        )
    except Exception:
        print("Не удалось сгенерировать датасет для обучения модели")
        prompt_pause('Нажмите любую клавишу для выхода')
        return

    print()
    print('-'*20)
    print()

    print('Выберите функцию стоимости: ')
    print('1 - MSE')
    print('2 - MAE')
    loss_func = prompt_choice('', {'1', '2'})

    if loss_func == '2':
        loss_fn = torch.nn.MAELoss()
    else:
        loss_fn = torch.nn.MSELoss()
        
    print()
    print('-'*20)
    print()

    print('Выберите оптимизатор: ')
    print('1 - SGD')
    print('2 - AdamW')
    optimizer_choice = prompt_choice('', {'1', '2'})
    if optimizer_choice == '1':
        optimizer = torch.optim.SGD(model)
    else:
        optimizer = torch.optim.AdamW(model)
    

    print()
    print('-'*20)
    print()

    print('Выберите количество эпох (от 1 до 1000): ')
    num_epoch = prompt_int('', min_value=1, max_value=1000)

    try:
        for epoch in range(num_epoch):
            y_pred = model(X_train)

            loss = loss_fn(y_pred, y_train)

            print(f'epoch {epoch+1}: {loss.item()}')
        
            optimizer.zero_grad()
            model.backward(loss.backward())
            optimizer.step()
    except Exception:
        print("Произошла ошибка при попытке обучить модель")
        prompt_pause('Нажмите любую клавишу для выхода')
        return
        

    print()
    print('='*40)
    prompt_pause('Модель обучена!')
    print('='*40)

    try:
        y_pred = model(X_test)
    except Exception:
        print("Не удалось проверить модель на тестовых данных")
        prompt_pause('Нажмите любую клавишу для выхода')
        return
    
    print()
    print('='*40)
    print(f'Ошибка на тестовых данных: {loss_fn(y_pred, y_test).item()}')
    print('='*40)
    print()
    
    try:
        _save_weights(model, os.path.join(path, 'weights.npz'))
    except Exception:
        print("Не удалось сохранить веса модели")
        prompt_pause('Нажмите любую клавишу для выхода')
        return

    learning_info = {
        'epoch': num_epoch,
        'optimizer': optimizer.__class__.__name__,
        'lr': optimizer.lr,
        'loss': loss_fn.__class__.__name__,
        'test': loss_fn(y_pred, y_test).item(),
    }

    try:
        with open(os.path.join(path, 'learning_info.json'), 'w', encoding='utf-8') as f:
            json.dump(learning_info, f, indent=2, ensure_ascii=False)
    except Exception:
        print("Не удалось сохранить параметры обучения")
        prompt_pause('Нажмите любую клавишу для выхода')
        return

    print()
    print('-'*20)
    print('Веса модели обновлены, данные записаны в файлы')
    print('-'*20)
    print()

    print()
    print('-'*20)
    prompt_pause('Нажмите любую клавишу для выхода')
    return


def _save_weights(model, path):
    weights_dict = {}

    layer_idx = 0
    for layer in model.layers:
        if hasattr(layer, "parameters"):
            weights_dict[f"W_{layer_idx}"] = layer.weights
            weights_dict[f"b_{layer_idx}"] = layer.bias
            layer_idx += 1

    np.savez(path, **weights_dict)