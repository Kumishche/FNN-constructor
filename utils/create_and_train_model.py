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
    activation = input('activation (relu, sigmoid): ').lower() or 'relu'
    seed = input('seed (Enter, чтобы пропустить): ')
    print('-'*20)
    print()

    layers = []
    prev_size = input_size

    if seed:
        np.random.seed(seed)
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
    path = input('Укажите название модели: ')

    config = {
        'input_layer': input_size,
        'hidden_layers': hidden_layers,
        'output_layer': output_size,
        'activation': activation
    }
    settings = load_settings()
    if not settings:
        print('Не удалось сохранить модель')
        return
    
    with open(os.path.join(settings['path'], path), 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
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
        n_samples=500,
        test_ratio=0.2,
        noise_std=0.01
    )

    print('-'*20)
    print('Выберите функцию стоимости: ')
    print('1 - MSE')
    print('2 - MAE')

    while (True):
        loss_func = input().lower()
        if loss_func == 'mae':
            loss_fn = torch.nn.MAELoss()
            break
        elif loss_func == 'mse':
            loss_fn = torch.nn.MAELoss()
            break
        else:
            print("Неверный ввод, повторите: ")
        
    print('-'*20)
    print()

    optimizer = torch.optim.SGD(model, lr=0.001)

    for epoch in range(250):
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
    print(f'Ошибка на тестовых данных: {loss_fn(y_pred, y_test).item()}')

    print()
    print('='*40)
    input('Нажмите любую клавишу для выхода')
    return
