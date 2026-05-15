# fine_tuning/training/trainer.py
import sys
import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm
import mlflow
import mlflow.pytorch

# 1. Configurazione dei percorsi per importare i moduli correttamente
current_dir = os.path.dirname(os.path.abspath(__file__))
fine_tuning_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(fine_tuning_dir)

from data.dataset import get_dataloaders
from model.model import EncoderClassifier

def run_experiment(lr, d_model, batch_size, epochs=3, nhead=4, num_layers=2):
    """
    Esegue una singola sessione di training con i parametri specificati
    e traccia tutto su MLflow.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    
    # nome della run
    run_name = f"LR_{lr}_Dim_{d_model}_BS_{batch_size}"
    print(f"\n{'='*50}")
    print(f" INIZIO ESPERIMENTO: {run_name}")
    print(f"{'='*50}")

    # tracciamento di MLflow
    with mlflow.start_run(run_name=run_name):
        
        # LOG PARAMS: Salviamo le configurazioni iniziali
        mlflow.log_params({
            "learning_rate": lr,
            "d_model": d_model,
            "batch_size": batch_size,
            "epochs": epochs,
            "nhead": nhead,
            "num_layers": num_layers,
            "device": str(device)
        })

        # Preparazione Dati
        train_loader, test_loader, vocab_size = get_dataloaders(batch_size=batch_size, max_length=128)

        # Inizializzazione Modello
        model = EncoderClassifier(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=d_model * 2,
            num_classes=4 
        )
        model.to(device)

        # Ottimizzatore e Loss
        optimizer = AdamW(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        # Loop di Addestramento
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            
            progress_bar = tqdm(train_loader, desc=f"Epoca {epoch+1}/{epochs} [Train]", leave=False)
            
            for batch in progress_bar:
                optimizer.zero_grad()
                
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                total_loss += loss.item()
                progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
                
            avg_train_loss = total_loss / len(train_loader)
            
            # Fase di Test
            model.eval()
            correct_preds = 0
            total_preds = 0
            
            with torch.no_grad():
                for batch in tqdm(test_loader, desc=f"Epoca {epoch+1}/{epochs} [Test]", leave=False):
                    input_ids = batch['input_ids'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    labels = batch['labels'].to(device)
                    
                    logits = model(input_ids, attention_mask)
                    _, preds = torch.max(logits, dim=1)
                    
                    correct_preds += torch.sum(preds == labels).item()
                    total_preds += labels.size(0)
                    
            test_acc = correct_preds / total_preds
            
            print(f"Epoca {epoch+1} completata -> Loss: {avg_train_loss:.4f} | Accuracy: {test_acc:.4f}")
            
            # LOG METRICS
            mlflow.log_metric("train_loss", avg_train_loss, step=epoch)
            mlflow.log_metric("test_accuracy", test_acc, step=epoch)

        # salvo su mlflow
        mlflow.pytorch.log_model(model, "final_model", serialization_format="pt2")
        print(f" Esperimento {run_name} concluso e salvato su MLflow!")

if __name__ == "__main__":
    mlflow.set_experiment("NLP_Encoder_From_Scratch")
    
    esperimenti = [
        {"lr": 5e-4, "d_model": 128, "batch_size": 32}, # Esperimento 1 (Veloce)
        {"lr": 1e-4, "d_model": 128, "batch_size": 32}, # Esperimento 2 (Lento)
    ]
    
    for exp in esperimenti:
        run_experiment(
            lr=exp["lr"], 
            d_model=exp["d_model"], 
            batch_size=exp["batch_size"], 
            epochs=2  
        )
        
    print("\n🎉 Finito! Apri il terminale e digita: mlflow ui")