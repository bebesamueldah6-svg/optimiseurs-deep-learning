| Algorithme | ε | Exactitude test (maison) | Exactitude test (torch.optim) | s / époque (maison) |
|---|---|---|---|---|
| SGD | 0.1 | 0.975 | 0.975 | 0.025 |
| SGD + Momentum | 0.03 | 0.981 | 0.981 | 0.029 |
| SGD + Nesterov | 0.03 | 0.978 | 0.978 | 0.037 |
| Adagrad | 0.05 | 0.978 | 0.978 | 0.042 |
| RMSprop | 0.001 | 0.981 | 0.981 | 0.037 |
| RMSprop + Momentum | 0.0003 | 0.978 | 0.981 | 0.041 |
| RMSprop + Nesterov | 0.0003 | 0.981 | — | 0.058 |
| Adam | 0.001 | 0.978 | 0.978 | 0.050 |
