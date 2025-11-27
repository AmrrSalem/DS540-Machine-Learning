# 🚀 Quick Start Guide

## Get Up and Running in 5 Minutes!

### Step 1: Install Dependencies (2 minutes)

```bash
# Create virtual environment
python -m venv venv

# Activate it
source venv/bin/activate  # On macOS/Linux
# OR
venv\Scripts\activate     # On Windows

# Install packages
pip install -r requirements.txt
```

### Step 2: Run the Notebook (2 minutes)

```bash
# Launch Jupyter
jupyter notebook

# Open rl_recommender_system.ipynb
# Run all cells (Cell -> Run All)
```

The notebook will:
- ✅ Download MovieLens dataset automatically
- ✅ Train Q-Learning agent (~5 minutes)
- ✅ Train DQN agent (~10 minutes)
- ✅ Generate evaluation results
- ✅ Create visualizations

### Step 3: Launch Dashboard (1 minute)

```bash
# In a new terminal
streamlit run streamlit_app.py
```

Then open your browser to: **http://localhost:8501**

---

## 🎯 What to Explore First

### In the Notebook:
1. **Section 3**: See the dataset statistics
2. **Section 6**: Watch training progress
3. **Section 7**: Compare agent performance
4. **Section 7 (bottom)**: Get example recommendations

### In the Dashboard:
1. **Performance Metrics Tab**: Compare all agents
2. **Interactive Recommendations Tab**: Try it yourself!
3. **Training Progress Tab**: See learning curves
4. **Documentation Tab**: Understand the theory

---

## 🐛 Troubleshooting

### Dataset Download Issues?
If MovieLens fails to download automatically:
```bash
# Manual download
wget https://files.grouplens.org/datasets/movielens/ml-100k.zip
unzip ml-100k.zip
```

### Import Errors?
```bash
# Reinstall dependencies
pip install --upgrade -r requirements.txt
```

### GPU Not Detected?
DQN will automatically fall back to CPU. To force GPU:
```python
# In the notebook
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using: {device}")
```

### Streamlit Port Conflict?
```bash
# Use different port
streamlit run streamlit_app.py --server.port 8502
```

---

## 💡 Quick Tips

1. **First Time?** Start with the notebook to understand the concepts
2. **Want Visuals?** Go straight to the dashboard
3. **Limited Time?** Run just the DQN training (it's faster and better)
4. **GPU Available?** Training will be 3-5x faster
5. **Experimenting?** Adjust hyperparameters in the notebook

---

## 📧 Need Help?

- Check the [Full README](README.md) for detailed documentation
- Review the Documentation tab in the dashboard
- Open an issue on GitHub
- Contact: [Your Email]

---

## 🎓 Learning Path

**Beginner** (Just want to see it work):
1. Run notebook → See results
2. Open dashboard → Explore visualizations

**Intermediate** (Want to understand):
1. Read Section 2 in notebook (Theory)
2. Study the RL Framework section
3. Experiment with hyperparameters

**Advanced** (Want to extend):
1. Check `evaluation_metrics.py` for custom metrics
2. Modify reward function in notebook
3. Implement Actor-Critic or DDPG
4. Try different state representations

---

Happy Learning! 🎉
