#  QUICK START GUIDE

## Step-by-Step Instructions for Beginners

###  Prerequisites Check
Before starting, make sure you have:
- [ ] Python 3.9 or newer installed
- [ ] pip package manager working
- [ ] At least 4GB of free RAM
- [ ] Internet connection for package downloads

---

##  Installation (5 minutes)

### 1. Download the Project
```bash
# If you have git:
git clone [your-repo-url]
cd harry_potter_language_model

# Or download and extract the ZIP file
```

### 2. Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac/Linux
python3 -m venv venv
source venv/bin/activate
```

**You should see (venv) at the start of your command line**

### 3. Install Packages
```bash
pip install -r requirements.txt
```

**This will take 2-3 minutes. Wait for it to complete!**

---

##  Training the Model (30-60 minutes)

### Option A: Using Jupyter Notebook (Easier)

1. **Start Jupyter:**
   ```bash
   jupyter notebook
   ```
   This opens your web browser automatically

2. **Open the notebook:**
   - Click on `Harry_Potter_Language_Model.ipynb`

3. **Run all cells:**
   - Click "Cell" → "Run All" in the menu
   - OR press Shift+Enter on each cell one by one

4. **Wait for training:**
   - CPU: ~30-60 minutes
   - You'll see progress bars
   - Final loss should be around 0.3-0.4

5. **Check for success:**
   - Look for "✓ Training completed!"
   - Check that `artefacts/` folder contains:
     - `harry_potter_lstm_model.pt`
     - `vocab.json`

### Option B: Google Colab (Faster with Free GPU)

1. Upload notebook to Google Colab
2. Change runtime to GPU: Runtime → Change runtime type → GPU
3. Upload `harry_potter_sample.txt` to Colab
4. Run all cells
5. Download the `artefacts/` folder when done

---

##  Running the Web App (2 minutes)

### 1. Navigate to app folder
```bash
cd app
```

### 2. Start the server
```bash
python app.py
```

### 3. Open your browser
Go to: **http://localhost:5001**

### 4. Generate text!
- Type a prompt like "Harry Potter"
- Click "Generate Magical Text"
- Enjoy your AI-generated Harry Potter story!

---

##  Quick Tips

### Best Prompts to Try:
```
Harry Potter
Hogwarts
The wizard
Dumbledore said
Professor McGonagall
The Forbidden Forest
```

### Temperature Guide:
- **0.5** - Safe, coherent text (recommended for first try)
- **0.8** - Good balance
- **1.2** - More creative
- **1.5** - Very creative (may be weird)

### Max Words:
- Start with **50 words**
- Increase to 100 if you like the results
- Don't go above 200 (gets repetitive)

---

##  Common Issues

### "Command not found: python"
Try `python3` instead of `python`

### "No module named 'torch'"
```bash
pip install torch torchtext flask tqdm
```

### "Port 5001 already in use"
Edit `app/app.py`, line 273, change:
```python
app.run(host='0.0.0.0', port=5002, debug=True)  # Use 5002
```

### Model generates nonsense
- Did you train for 30 epochs? (Check notebook output)
- Try lowering temperature to 0.5
- Check that `artefacts/` files exist

### Training is very slow
- Normal on CPU (30-60 min)
- Use Google Colab for faster training with free GPU
- Or reduce EPOCHS to 20 for quicker testing

---

##  File Checklist

After setup, you should have:
```
 Harry_Potter_Language_Model.ipynb
 README.md
 requirements.txt
 harry_potter_data/harry_potter_sample.txt
 app/app.py
 app/templates/index.html

After training:
 artefacts/harry_potter_lstm_model.pt
 artefacts/vocab.json
```

---

##  Success Checklist

- [ ] Installed all packages without errors
- [ ] Ran notebook successfully (30 epochs completed)
- [ ] Generated files in `artefacts/` folder
- [ ] Started Flask app without errors
- [ ] Opened website in browser
- [ ] Generated text successfully

---

##  Still Having Issues?

1. **Check Python version:** `python --version` (must be 3.9+)
2. **Check all files exist** (see checklist above)
3. **Read error messages carefully**
4. **Check the main README.md** for more detailed help
5. **Review code comments** in notebook and app.py

---

##  Next Steps

Once everything works:
1. Experiment with different prompts
2. Try different temperature values
3. Read the code comments to understand how it works
4. Modify hyperparameters and retrain
5. Add your own Harry Potter text data

---


