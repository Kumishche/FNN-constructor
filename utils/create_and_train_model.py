import numpy as np

import torch
from .dataset_generation import generate_dataset

def createAndTrainModel():

    input_size = input("input size: ")
    hidden_layers = input('hidden layers: ').split()
    output_size = input('output size: ')
    activation = input('acitvation: ')
    seed = input('seed: ')

    model = torch.nn.Sequential(
        torch.nn.Linear(3, 12),
        torch.nn.ReLU(),
        torch.nn.Linear(12, 1)
    )
    
    loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.SGD(model, lr=0.001)


    if input('Обучить модель? (y/n)').lower() == 'n':
        return
    

    X_train, y_train, X_test, y_test = generate_dataset(
        n_samples=500,
        test_ratio=0.2,
        noise_std=0.01
    )

    lr = 0.01

    for epoch in range(250):
        y_pred = model(X_train)

        loss = loss_fn(y_pred, y_train)

        print(f'epoch {epoch+1}: {loss.item()}')
    
        optimizer.zero_grad()
        model.backward(loss.backward())
        # optimizer.step(model)

        for i in range(len(model.layers)):
            if hasattr(model.layers[i], "parameters"):
                model.layers[i].weights -= lr*model.layers[i].grad_w
                model.layers[i].bias -= lr*model.layers[i].grad_b

        if epoch % 10 == 0:
            print(model.parameters()[0][0][0])
        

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
    print(loss_fn(y_pred, y_test).item())

    print()
    print('='*40)
    input('Выйти')
    return
