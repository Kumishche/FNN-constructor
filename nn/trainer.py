class Trainer:
    def __init__(self, model, loss_fn, optimizer):
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer

    def fit(self, train_data, epochs):
        for epoch in range(epochs):
            total_loss = 0

            for x, y in train_data:
                prediction = self.model.forward(x)

                loss = self.loss_fn.forward(prediction, y)
                total_loss += loss

                grad = self.loss_fn.backward(prediction, y)

                self.model.backward(grad)

                self.optimizer.step()
                self.optimizer.zero_grad()

            print(f"Epoch {epoch}: Loss = {total_loss}")