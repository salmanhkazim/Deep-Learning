# Deep Learning (Weekly Notebooks)

A hands-on deep learning learning path from first-principles (backprop in NumPy) to modern generative AI (Transformers, PEFT fine-tuning, VAE, and diffusion/DreamBooth).  
Each notebook is self-contained and focuses on a specific topic with practical exercises and experiments.

---

## Contents

### Week 01 — Foundations (NumPy)
- **week01_backprop.ipynb**  
  Build a neural network from scratch: Dense/ReLU layers, forward/backward, softmax cross-entropy, numerical gradient checking, MNIST training.
- **week01_adaptive_sgd.ipynb**  
  Logistic regression with polynomial features + optimizers: SGD, Momentum, Adagrad, RMSProp, Adam. Visualizes decision boundaries and loss curves.

### Week 02 — Autodiff & PyTorch basics
- **week02_autodiff_seminar.ipynb**  
  PyTorch tensor operations, autograd fundamentals, and training workflow.
- **week02_autodiff_hw.ipynb**  
  Tensor programming tasks + Conway’s Game of Life with conv2d + MLP classification (NotMNIST).

### Week 03 — Convolutional Networks (CIFAR-10)
- **week03_convnets.ipynb**  
  CNN baselines and improvements (BatchNorm, dropout, augmentations), training loops, and model comparisons.

### Week 04 — Fine-tuning & Transfer Learning
- **week04_finetuning.ipynb**  
  Transfer learning with pretrained CNNs, improved training loop (scheduler, early stopping, clipping), experiments with focal loss and class imbalance.

### Week 05 — Interpretability
- **week05_interpretability.ipynb**  
  Gradient-based explanations (SmoothGrad-style) and SHAP-based attribution; layer-level explanations for deep nets.

### Week 06 — NLP fundamentals
- **week06_nlp_seminar.ipynb**  
  Word embeddings (gensim), visualization (PCA/t-SNE), and text classification with TF-IDF and vector baselines.
- **week06_nlp_hw.ipynb**  
  Salary prediction from text + categorical features (multi-branch neural model), batching utilities, and token-level explanation visualization.

### Week 07 — Language Models (RNN-based)
- **week07_lm_seminar.ipynb**  
  LM objective, cross-entropy/perplexity, training vs inference considerations.
- **week07_lm_hw.ipynb**  
  RNN/GRU language model for next-token prediction + autoregressive generation.

### Week 08 — Transformers
- **week08_transformer_seminar.ipynb**  
  Self-attention, Q/K/V, masking, positional encodings, transformer blocks.
- **week08_transformer_hw.ipynb**  
  Transformer language model implementation + causal masking + generation.

### Week 09 — LLM practice
- **week09_llm_practice_prompting.ipynb**  
  Prompting patterns (zero/few-shot, prompt variations) and qualitative evaluation.
- **week09_llm_practice_peft.ipynb**  
  Parameter-efficient fine-tuning (LoRA/PEFT) with frozen base model.

### Week 10 — VAEs
- **week10_generative_hw_vae.ipynb**  
  Variational Autoencoder with reparameterization trick, KL term, sampling/interpolation.

### Week 11 — Diffusion & DreamBooth
- **week11_diffusion_dreambooth_training.ipynb**  
  Diffusion fine-tuning workflow (DreamBooth): concept tokens, noise scheduling, UNet loss, post-training generation.
