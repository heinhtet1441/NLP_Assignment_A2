"""
Flask Web Application for Harry Potter Language Model
This application loads the trained LSTM model and provides a web interface
for generating Harry Potter-style text based on user prompts.
"""

import json
import torch
import torch.nn as nn
from pathlib import Path 
import torch.nn.functional as F 
from torchtext.data.utils import get_tokenizer
from flask import Flask, render_template, request


# ============================================================================
# CONFIGURATION
# ============================================================================

# Get the base directory (parent of 'app' folder)
base_dir = Path(__file__).resolve().parent.parent
print(f"Base directory: {base_dir}")

# Path to saved model and vocabulary
artefacts_dir = base_dir / 'artefacts'

# Device configuration (use GPU if available, otherwise CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Model hyperparameters (must match training configuration)
EMB_DIM = 128       # Embedding dimension
HIDDEN_DIM = 256    # LSTM hidden dimension
NUM_LAYERS = 2      # Number of LSTM layers


# ============================================================================
# MODEL DEFINITION (Must match the training notebook exactly!)
# ============================================================================

class LSTMLM(nn.Module):
    """
    LSTM Language Model for text generation.
    
    This class defines the exact same architecture used during training.
    It must match the notebook model to load the saved weights correctly.
    """
    
    def __init__(self, vocab_size, emb_dim=128, hidden_dim=256, 
                 num_layers=2, dropout=0.2, pad_idx=0):
        """
        Initialize the LSTM Language Model.
        
        Args:
            vocab_size (int): Number of unique words in vocabulary
            emb_dim (int): Dimension of word embeddings
            hidden_dim (int): Dimension of LSTM hidden state
            num_layers (int): Number of LSTM layers
            dropout (float): Dropout probability for regularization
            pad_idx (int): Index of the padding token
        """
        super().__init__()
        
        # Embedding layer: converts word IDs to dense vectors
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        
        # LSTM layer: processes sequences and captures context
        self.lstm = nn.LSTM(
            emb_dim,                          # Input size
            hidden_dim,                       # Hidden state size
            num_layers=num_layers,            # Number of layers
            batch_first=True,                 # Input shape: (batch, seq, feature)
            dropout=dropout if num_layers > 1 else 0.0  # Dropout between layers
        )
        
        # Fully connected output layer: predicts next word
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        """
        Forward pass through the model.
        
        Args:
            x (torch.Tensor): Input token IDs, shape (batch, sequence_length)
            hidden (tuple): Previous hidden state (h_n, c_n) or None
        
        Returns:
            logits (torch.Tensor): Raw predictions, shape (batch, seq_len, vocab_size)
            hidden (tuple): Updated hidden state (h_n, c_n)
        """
        # Convert token IDs to embeddings
        x = self.embedding(x)
        
        # Process through LSTM
        out, hidden = self.lstm(x, hidden)
        
        # Generate predictions for each position
        logits = self.fc(out)
        
        return logits, hidden


# ============================================================================
# LOAD VOCABULARY
# ============================================================================

print("Loading vocabulary...")
vocab_path = artefacts_dir / 'vocab.json'

# Check if vocab file exists
if not vocab_path.exists():
    raise FileNotFoundError(
        f"Vocabulary file not found at {vocab_path}. "
        f"Please run the training notebook first to generate artefacts."
    )

# Load vocabulary mappings
with vocab_path.open('r', encoding='utf-8') as f:
    vocab_data = json.load(f)

# Extract mappings
itos = vocab_data['itos']  # Index to String: list where index → token
stoi = vocab_data['stoi']  # String to Index: dict where token → index

# Get special token indices
UNK_ID = stoi.get('<unk>', 1)  # Unknown token ID (default 1)
PAD_ID = stoi.get('<pad>', 0)  # Padding token ID (default 0)

# Vocabulary size
VOCAB_SIZE = len(itos)
print(f"✓ Vocabulary loaded: {VOCAB_SIZE:,} unique words")

# Initialize tokenizer (must match training tokenizer)
tokenizer = get_tokenizer('basic_english')


# ============================================================================
# TEXT PROCESSING FUNCTIONS
# ============================================================================

def basic_tokenize(text: str):
    """
    Tokenize text into words.
    Uses the same tokenizer as training to ensure consistency.
    
    Args:
        text (str): Input text to tokenize
    
    Returns:
        list: List of tokens (words)
    """
    return tokenizer(text)


def encode_tokens(tokens):
    """
    Convert tokens to their numerical IDs using vocabulary.
    Unknown words are mapped to <unk> token.
    
    Args:
        tokens (list): List of string tokens
    
    Returns:
        list: List of token IDs (integers)
    """
    return [stoi.get(t, UNK_ID) for t in tokens]


def decode_ids(ids):
    """
    Convert token IDs back to words.
    
    Args:
        ids (list): List of token IDs (integers)
    
    Returns:
        str: Decoded text with words separated by spaces
    """
    return ' '.join(itos[i] for i in ids)


# ============================================================================
# LOAD TRAINED MODEL
# ============================================================================

print("Loading trained model...")
model = LSTMLM(
    vocab_size=VOCAB_SIZE,
    emb_dim=EMB_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    pad_idx=PAD_ID
).to(device)

# Load saved model weights
state_path = artefacts_dir / 'harry_potter_lstm_model.pt'

# Check if model file exists
if not state_path.exists():
    raise FileNotFoundError(
        f"Model file not found at {state_path}. "
        f"Please run the training notebook first to generate artefacts."
    )

# Load weights and set to evaluation mode
model.load_state_dict(torch.load(state_path, map_location=device))
model.eval()  # Set to evaluation mode (disables dropout)
print("✓ Model loaded successfully")


# ============================================================================
# TEXT GENERATION FUNCTION
# ============================================================================

@torch.no_grad()  # Disable gradient calculation for faster inference
def generate_text(prompt: str, max_new_tokens: int = 50, temperature: float = 1.0):
    """
    Generate text continuation from a given prompt.
    
    This function implements autoregressive text generation:
    1. Encode the prompt into token IDs
    2. Feed prompt through model to get initial hidden state
    3. Generate one word at a time by:
       - Predicting probability distribution over vocabulary
       - Sampling next word based on probabilities
       - Feeding that word back into model
    4. Repeat until max_new_tokens is reached
    
    Args:
        prompt (str): Starting text for generation
        max_new_tokens (int): Number of new words to generate (default: 50)
        temperature (float): Controls randomness in sampling (default: 1.0)
            - Lower (0.1-0.5): More predictable, coherent text
            - Medium (0.8-1.2): Balanced creativity
            - Higher (1.5-2.0): More creative but less coherent
    
    Returns:
        str: Generated text including the original prompt
    """
    # Clean and validate prompt
    prompt = prompt.strip()
    if not prompt:
        return ''
    
    # Tokenize and numericalize prompt
    tokens = basic_tokenize(prompt)
    ids = encode_tokens(tokens)
    
    # Convert to PyTorch tensor and move to device
    x = torch.tensor([ids], dtype=torch.long, device=device)
    hidden = None  # Initialize hidden state
    
    # Warm-up pass: process entire prompt through model
    # This sets up the hidden state with context from the prompt
    logits, hidden = model(x, hidden)
    
    # Generate new tokens one at a time
    for _ in range(max_new_tokens):
        # Get logits for next token (last position in sequence)
        next_logits = logits[0, -1, :] / max(float(temperature), 1e-8)
        
        # Convert logits to probabilities using softmax
        probs = F.softmax(next_logits, dim=-1)
        
        # Sample next token from probability distribution
        # Higher probability words are more likely to be selected
        next_id = torch.multinomial(probs, num_samples=1).item()
        
        # Add generated token to sequence
        ids.append(next_id)
        
        # Prepare next input: just the newly generated token
        x = torch.tensor([[next_id]], dtype=torch.long, device=device)
        
        # Get predictions for next position
        logits, hidden = model(x, hidden)
    
    # Decode token IDs back to text
    return decode_ids(ids)


# ============================================================================
# FLASK WEB APPLICATION
# ============================================================================

# Initialize Flask app
app = Flask(__name__)


@app.route('/', methods=['GET', 'POST'])
def index():
    """
    Main route handler for the web application.
    
    GET request: Display the form
    POST request: Process form data and generate text
    
    Returns:
        Rendered HTML template with generation results
    """
    # Default values
    generated = ''
    prompt = ''
    max_new_tokens = 60
    temperature = 0.9
    
    # Handle form submission
    if request.method == 'POST':
        # Get form data
        prompt = request.form.get('prompt', '')
        max_new_tokens = int(request.form.get('max_new_tokens', 60))
        temperature = float(request.form.get('temperature', 0.9))
        
        # Generate text if prompt is provided
        if prompt:
            try:
                generated = generate_text(
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature
                )
            except Exception as e:
                generated = f"Error generating text: {str(e)}"
    
    # Render template with results
    return render_template(
        'index.html',
        prompt=prompt,
        generated=generated,
        max_new_tokens=max_new_tokens,
        temperature=temperature
    )


# ============================================================================
# RUN APPLICATION
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*60)
    print("Harry Potter Language Model - Web Application")
    print("="*60)
    print("Server starting...")
    print("Access the application at: http://localhost:5001")
    print("Press Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    # Run Flask development server
    # host='0.0.0.0': Accept connections from any IP address
    # port=5001: Run on port 5001
    # debug=True: Enable auto-reload and detailed error messages
    app.run(host='0.0.0.0', port=5001, debug=True)
