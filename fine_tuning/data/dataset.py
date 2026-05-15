import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader, Dataset

class AGNewsDataset(Dataset):
    def __init__(self, split="train", max_length=128):
        """
        Inizializza il dataset AG News e il tokenizer.
        """
        print(f"Caricamento dataset AG News ({split})...")
        self.dataset = load_dataset("ag_news", split=split)
        
        # Usiamo il tokenizer di DistilBERT: è veloce e ha un vocabolario 
        self.tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        self.max_length = max_length
        self.vocab_size = self.tokenizer.vocab_size

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        text = item['text']
        label = item['label']

        # Tokenizzazione: converte le parole in ID numerici e applica il padding
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def get_dataloaders(batch_size=32, max_length=128):
    """
    Crea e restituisce i DataLoader per il training e il testing.
    Ritorna anche la dimensione del vocabolario, fondamentale per il modello.
    """
    train_data = AGNewsDataset(split="train", max_length=max_length)
    test_data = AGNewsDataset(split="test", max_length=max_length)
    
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
    
    print(f"Dimensione vocabolario: {train_data.vocab_size}")
    print(f"Batch nel train_loader: {len(train_loader)}")
    
    return train_loader, test_loader, train_data.vocab_size

# Blocco di test per verificare che tutto funzioni se esegui solo questo file
if __name__ == "__main__":
    train_loader, test_loader, vocab_size = get_dataloaders(batch_size=16)
    batch = next(iter(train_loader))
    print("\nTest superato! Forma dei tensori nel primo batch:")
    print(f"Input IDs: {batch['input_ids'].shape}")
    print(f"Attention Mask: {batch['attention_mask'].shape}")
    print(f"Labels: {batch['labels'].shape}")