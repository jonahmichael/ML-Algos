import numpy as np

class LinearRegression:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.lr = learning_rate
        self.epochs = epochs
        self.w = 0
        self.b = 0

    def predict(self, X):
        return self.w * X + self.b

    def fit(self, X, y):
        n = len(X)

        for epoch in range(self.epochs):
            y_pred = self.predict(X)

            # Gradients
            dw = (-2/n) * np.sum((y - y_pred) * X)
            db = (-2/n) * np.sum(y - y_pred)

            # Update
            self.w -= self.lr * dw
            self.b -= self.lr * db

            # Optional: track loss
            if epoch % 100 == 0:
                loss = np.mean((y - y_pred) ** 2)
                print(f"Epoch {epoch} | Loss: {loss:.4f} | w: {self.w:.4f} | b: {self.b:.4f}")

    def score(self, X, y):
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot)  # R² score
      
      
# Toy dataset — roughly linear
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
y = np.array([2.1, 4.0, 5.9, 8.1, 10.0, 11.9, 14.2, 15.8, 18.1, 20.0], dtype=float)

model = LinearRegression(learning_rate=0.01, epochs=1000)
model.fit(X, y)

print(f"\nFinal w: {model.w:.4f}")
print(f"Final b: {model.b:.4f}")
print(f"R² Score: {model.score(X, y):.4f}")

# Predict
print(f"Prediction for x=11: {model.predict(11):.4f}")


'''
Output: 
PS D:\ML-Algos> & "C:\Program Files\Python313\python.exe" "d:/ML-Algos/. Linear Models/1.1 Linear Regression.py"

Epoch 0 | Loss: 154.1330 | w: 1.5406 | b: 0.2202
Epoch 100 | Loss: 0.0188 | w: 1.9730 | b: 0.1933
Epoch 200 | Loss: 0.0154 | w: 1.9813 | b: 0.1361
Epoch 300 | Loss: 0.0139 | w: 1.9867 | b: 0.0985
Epoch 400 | Loss: 0.0133 | w: 1.9902 | b: 0.0738
Epoch 500 | Loss: 0.0130 | w: 1.9925 | b: 0.0576
Epoch 600 | Loss: 0.0129 | w: 1.9941 | b: 0.0470
Epoch 700 | Loss: 0.0129 | w: 1.9951 | b: 0.0400
Epoch 800 | Loss: 0.0128 | w: 1.9957 | b: 0.0354
Epoch 900 | Loss: 0.0128 | w: 1.9961 | b: 0.0324

Final w: 1.9964
Final b: 0.0305
R² Score: 0.9996
Prediction for x=11: 21.9911
PS D:\ML-Algos> 

'''
