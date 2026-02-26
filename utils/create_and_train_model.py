import torch
import json
import os
import numpy as np
# from pathlib import Path

from .dataset_generation import generate_dataset
from .settings_menu import load_settings

def createAndTrainModel():
    print('-'*20)
    input_size = int(input("input size: "))
    hidden_layers = list(map(int, input('hidden layers (через пробел): ').split()))
    output_size = int(input('output size: '))
    print('activation (1 - relu, 2 - sigmoid): ')
    while (True):
        activation = input()
        if activation == '1' or activation == '2':
            break
        print('Некорректный ввод, повторите: ')
        
    seed = input('seed (Enter, чтобы пропустить): ')
    print('-'*20)
    print()

    layers = []
    prev_size = input_size

    if seed:
        np.random.seed(int(seed))
    else:
        np.random.seed(52)
    
    for hidden_size in hidden_layers:
        layers.append(torch.nn.Linear(prev_size, hidden_size))
        if activation == 'relu':
            layers.append(torch.nn.ReLU())
        elif activation == 'sigmoid':
            layers.append(torch.nn.Sigmoid())
        prev_size = hidden_size
    
    layers.append(torch.nn.Linear(prev_size, output_size))
    
    model = torch.nn.Sequential(*layers)

    print('*'*40)
    print("* Модель успешно создана! *")
    print('*'*40)

    print()
    print('Укажите название модели: ')
    while (True):
        name = input()
        if name != '':
            break
        print('Некорретный ввод, повторите: ')

    config = {
        'input_layer': input_size,
        'hidden_layers': hidden_layers,
        'output_layer': output_size,
        'activation': {'1': 'relu', '2': 'sigmoid'}[activation],
        'seed': int(seed) if seed else None
    }
    settings = load_settings()
    if not settings:
        print('Не удалось сохранить модель')
        return
    
    path = os.path.join(settings['path'], name)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    _save_weights(model, os.path.join(path, 'weights.npz'))
                  
    print('*'*40)
    print('* Модель успешно сохранена! *')
    print('*'*40)


    print()
    print('-'*20)
    print('Хотите сразу обучить модель?')
    print('1 - Да')
    print('2 - Нет')
    while (True):
        match input():
            case '1':
                break
            case '2':
                return
            case _:
                print('Неверный ввод, повторите попытку')

    X_train, y_train, X_test, y_test = generate_dataset(
        features=input_size,
        n_samples=1000,
        test_ratio=0.2,
        noise_std=0.01
    )

    print('-'*20)
    print('Выберите функцию стоимости: ')
    print('1 - MSE')
    print('2 - MAE')

    while (True):
        loss_func = input().lower()
        if loss_func == '2':
            loss_fn = torch.nn.MAELoss()
            break
        elif loss_func == '1':
            loss_fn = torch.nn.MSELoss()
            break
        else:
            print("Неверный ввод, повторите: ")
        
    print('-'*20)
    print()

    print('Выберите оптимизатор: ')
    print('1 - SGD')
    print('2 - AdamW')
    while (True):
        match input():
            case '1':
                optimizer = torch.optim.SGD(model, lr=0.001)
                break
            case '2':
                return
            case _:
                print('Некорректный ввод, повторите: ')
    

    print('Выберите количество эпох: ')
    num_epoch = 100
    while (True):
        num_epoch = int(input())
        if num_epoch <= 0 or num_epoch > 1000:
            print('Некорректный ввод, повторите: ')
            continue
        break

    for epoch in range(num_epoch):
        y_pred = model(X_train)

        loss = loss_fn(y_pred, y_train)

        print(f'epoch {epoch+1}: {loss.item()}')
    
        optimizer.zero_grad()
        model.backward(loss.backward())
        optimizer.step()
        

    print()
    print('='*40)
    input('Модель обучена!')

    print()
    x = [[0, 0, 0],
         [1, 1, 1],
         [2, 2, 2]
    ]
    y = model(x)
    print(y)
    print('='*40)


    y_pred = model(X_test)
    print()
    print('='*40)
    print(f'Ошибка на тестовых данных: {loss_fn(y_pred, y_test).item()}')
    print('='*40)
    print()
    
    _save_weights(model, os.path.join(path, 'weights.npz'))

    learning_info = {
        'epoch': num_epoch,
        'optimizer': optimizer.__class__.__name__,
        'lr': optimizer.lr,
        'loss': loss_fn.__class__.__name__,
        'test': loss_fn(y_pred, y_test).item(),
    }
    with open(os.path.join(path, 'learning_info.json'), 'w', encoding='utf-8') as f:
        json.dump(learning_info, f, indent=2, ensure_ascii=False)

    print('-'*20)
    print('Веса модели обновлены, данные записаны в файлы')
    print('-'*20)
    print()

    print('-'*20)
    input('Нажмите любую клавишу для выхода')
    return



def _save_weights(model, path):
    """
    Сохраняет веса модели в .npz
    """

    weights_dict = {}

    layer_idx = 0
    for layer in model.layers:
        if hasattr(layer, "parameters"):
            weights_dict[f"W_{layer_idx}"] = layer.weights
            weights_dict[f"b_{layer_idx}"] = layer.bias
            layer_idx += 1

    np.savez(path, **weights_dict)