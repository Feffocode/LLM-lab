import matplotlib.pyplot as plt

# I dati che hai appena generato
epochs = [1, 2, 3]
train_losses = [0.523834149612983, 0.32150678945283095, 0.2670933449089527]
test_accuracies = [0.8903, 0.9014, 0.9009]

plt.style.use('seaborn-v0_8-darkgrid')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Plot della Loss
ax1.plot(epochs, train_losses, 'b-o', linewidth=2, markersize=8)
ax1.set_title('Training Loss per Epoca', fontsize=14)
ax1.set_xlabel('Epoche', fontsize=12)
ax1.set_ylabel('Loss', fontsize=12)
ax1.set_xticks(epochs)

# Plot dell'Accuratezza
ax2.plot(epochs, test_accuracies, 'g-s', linewidth=2, markersize=8)
ax2.set_title('Test Accuracy per Epoca', fontsize=14)
ax2.set_xlabel('Epoche', fontsize=12)
ax2.set_ylabel('Accuracy', fontsize=12)
ax2.set_xticks(epochs)
ax2.set_ylim(0.85, 0.95) # Fissiamo i limiti per evidenziare il 90%

plt.tight_layout()
plt.savefig('learning_curves.png', dpi=300)
print("Grafico salvato come 'learning_curves.png' - Pronto per le slide!")
plt.show()