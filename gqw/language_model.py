#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Golden Quantum Wave Language Model

Implements a sequence prediction model based on the Tachyonic Field Resonator.
Token embeddings form a phase space where:
- Repulsion creates natural clustering of semantically related tokens
- Phase alignment encodes sequential relationships
- Crystallization at phi-resonance shells captures long-term dependencies
- Tachyonic transitions enable "attention-like" connections between distant tokens
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm, colors
import os
import time
from core import TachyonicFieldResonator, FieldConfig, PHI, DT
from typing import List, Dict, Tuple, Optional, Union, Any
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import brown

# Ensure output directory exists
os.makedirs("outputs", exist_ok=True)

class GoldenQuantumLM:
    """
    Golden Quantum Wave Language Model using phi-resonance shells.
    
    Tokens are embedded in a log-cylindrical phase space where:
    - Angular coordinate (θ) encodes token identity
    - Log-radial coordinate (ℓ) encodes semantic depth
    - Z-coordinate (rotor phase) encodes sequential position
    """
    
    def __init__(self, vocab_size: int = 10000, field_dim: int = 64, 
                embedding_dim: int = 128):
        """
        Initialize the Golden Quantum LM.
        
        Args:
            vocab_size: Maximum vocabulary size
            field_dim: Dimension of quantum field
            embedding_dim: Dimension of token embeddings
        """
        # Create field resonator configuration
        self.config = FieldConfig(
            max_tokens=vocab_size,
            m0=1.0,
            lambda_cutoff=PHI**2,
            sigma_gate=np.pi/PHI,
            freeze_epsilon=PHI**-3,
            levy_alpha=PHI,
            track_phi_n=8
        )
        
        # Create field resonator
        self.resonator = TachyonicFieldResonator(self.config)
        
        # Model parameters
        self.vocab_size = vocab_size
        self.field_dim = field_dim
        self.embedding_dim = embedding_dim
        
        # Vocabulary mapping
        self.token_to_id = {}  # str -> int
        self.id_to_token = {}  # int -> str
        
        # Embeddings
        self.token_embeddings = np.zeros((vocab_size, embedding_dim))
        
        # Current sequence context
        self.context_ids = []
        
        print(f"Initialized Golden Quantum LM")
        print(f"  Vocab size: {vocab_size}")
        print(f"  Field dimension: {field_dim}")
        print(f"  Embedding dimension: {embedding_dim}")
    
    def build_vocabulary(self, corpus: List[str], min_freq: int = 2):
        """
        Build vocabulary from corpus.
        
        Args:
            corpus: List of tokenized documents
            min_freq: Minimum token frequency to include in vocabulary
        """
        # Count token frequencies
        token_freq = {}
        for doc in corpus:
            for token in doc:
                token_freq[token] = token_freq.get(token, 0) + 1
        
        # Filter by frequency and limit to vocab_size
        sorted_tokens = sorted([(token, freq) for token, freq in token_freq.items()
                              if freq >= min_freq], key=lambda x: x[1], reverse=True)
        
        # Limit to vocab size
        vocab_tokens = [token for token, _ in sorted_tokens[:self.vocab_size]]
        
        # Create mappings
        self.token_to_id = {token: idx for idx, token in enumerate(vocab_tokens)}
        self.id_to_token = {idx: token for idx, token in enumerate(vocab_tokens)}
        
        print(f"Built vocabulary with {len(self.token_to_id)} tokens")
        
        # Initialize embeddings
        self.initialize_embeddings()
    
    def initialize_embeddings(self):
        """Initialize token embeddings using Golden Ratio distribution."""
        vocab_size = len(self.token_to_id)
        
        # Phase space coordinates (ℓ,θ,z) form the primary embedding structure
        for i in range(vocab_size):
            # Distribute angles evenly using golden ratio
            theta = 2 * np.pi * ((i * PHI) % 1)
            
            # Logarithmic depth based on token frequency rank
            # Frequent tokens are closer to core (smaller ℓ)
            ell = np.log(1 + i/vocab_size * PHI)
            
            # Initialize with zero z-phase (will be set during sequence processing)
            z = 0.0
            
            # Add token to resonator
            self.resonator.add_token(ell, theta, z)
        
        print(f"Initialized {vocab_size} token embeddings in phase space")
        
        # Visualize initial embeddings
        self.resonator.visualize_tokens(filename="outputs/initial_embeddings.png")
    
    def encode_sequence(self, sequence: List[str], evolve_steps: int = 50) -> List[int]:
        """
        Encode a sequence of tokens into the field.
        
        Args:
            sequence: List of tokens to encode
            evolve_steps: Number of field evolution steps to perform
            
        Returns:
            List of token IDs
        """
        # Reset field state
        self.resonator = TachyonicFieldResonator(self.config)
        
        # Convert tokens to IDs (skip unknown tokens)
        token_ids = []
        for token in sequence:
            if token in self.token_to_id:
                token_ids.append(self.token_to_id[token])
        
        # Inject tokens sequentially with spiral pattern
        for i, token_id in enumerate(token_ids):
            # Golden angle for spiral
            theta = 2 * np.pi * ((token_id * PHI) % 1)
            
            # Logarithmic radial depth based on token frequency rank
            # Common tokens are closer to core (smaller ℓ)
            ell = np.log(1 + token_id/self.vocab_size * PHI)
            
            # Z-coordinate represents sequential position
            z = (i * 2 * np.pi / PHI) % (2 * np.pi)
            
            # Add token to resonator
            self.resonator.add_token(ell, theta, z, strength=1.0)
        
        # Evolve field to stabilize
        print(f"Evolving field for {evolve_steps} steps...")
        self.resonator.evolve(steps=evolve_steps)
        
        # Store context
        self.context_ids = token_ids
        
        # Save field state visualization
        self.resonator.visualize_tokens(filename="outputs/encoded_sequence.png")
        self.resonator.visualize_phase_space_density(filename="outputs/encoded_sequence_density.png")
        
        return token_ids
    
    def get_token_probabilities(self, temperature: float = 1.0) -> np.ndarray:
        """
        Compute token probabilities based on current field state.
        
        Args:
            temperature: Sampling temperature (higher = more random)
            
        Returns:
            np.ndarray: Probability distribution over vocabulary
        """
        # Initialize probability distribution
        probs = np.zeros(self.vocab_size)
        
        # Compute energies for each token
        energies = np.zeros(self.vocab_size)
        
        # For each vocabulary token, compute its compatibility with the field
        for token_id in range(len(self.token_to_id)):
            if token_id >= self.resonator.n_active:
                # Skip tokens that weren't added to the resonator
                continue
                
            # Factors that influence probability:
            
            # 1. Token crystallization (crystallized = higher probability)
            crystal_factor = 5.0 if self.resonator.froz[token_id] else 1.0
            
            # 2. Token's phi-shell resonance (closer to integer phi-shells = higher probability)
            ell = self.resonator.pos[token_id, 0]
            phi_units = ell / np.log(PHI)
            phi_distance = np.abs(phi_units - np.round(phi_units))
            phi_factor = np.exp(-phi_distance * 2)
            
            # 3. Proximity to rotor phase (closer to current rotor = higher probability)
            theta = self.resonator.pos[token_id, 1]
            rotor = self.resonator.z_rotor
            phase_diff = np.abs(self.resonator.wrap_angle(theta - rotor))
            phase_factor = np.exp(-phase_diff / self.config.sigma_gate)
            
            # 4. Field strength (higher field strength = higher probability)
            field_factor = self.resonator.s[token_id]
            
            # Combine factors into energy score (negative energy = higher probability)
            energies[token_id] = -(crystal_factor * phi_factor * phase_factor * field_factor)
        
        # Convert energies to probabilities using softmax with temperature
        energies = np.array(energies)
        exp_energies = np.exp(-energies / temperature)
        probs = exp_energies / (np.sum(exp_energies) + 1e-10)
        
        return probs
    
    def predict_next_token(self, temperature: float = 1.0) -> str:
        """
        Predict the next token in the sequence.
        
        Args:
            temperature: Sampling temperature (higher = more random)
            
        Returns:
            str: Next token
        """
        # Get token probabilities
        probs = self.get_token_probabilities(temperature)
        
        # Sample next token ID
        next_id = np.random.choice(len(probs), p=probs)
        
        # Convert to token
        next_token = self.id_to_token.get(next_id, "[UNK]")
        
        return next_token
    
    def generate_sequence(self, prompt: List[str], length: int = 10, 
                         temperature: float = 1.0) -> List[str]:
        """
        Generate a sequence of tokens based on a prompt.
        
        Args:
            prompt: Initial prompt tokens
            length: Number of tokens to generate
            temperature: Sampling temperature
            
        Returns:
            List[str]: Generated sequence
        """
        # Encode prompt
        self.encode_sequence(prompt)
        
        # Generate sequence
        generated = prompt.copy()
        
        for _ in range(length):
            # Predict next token
            next_token = self.predict_next_token(temperature)
            
            # Add to generated sequence
            generated.append(next_token)
            
            # Update context by adding the new token to the field
            if next_token in self.token_to_id:
                token_id = self.token_to_id[next_token]
                # Use the existing token's coordinates to create consistency
                ell = np.log(1 + token_id/self.vocab_size * PHI)
                theta = 2 * np.pi * ((token_id * PHI) % 1)
                z = self.resonator.z_rotor
                
                # Add token to field
                self.resonator.add_token(ell, theta, z, strength=1.0)
                
                # Evolve field for a few steps to integrate new token
                self.resonator.evolve(steps=5)
        
        # Visualize final field state
        self.resonator.visualize_tokens(filename="outputs/generated_sequence.png")
        
        return generated
    
    def visualize_token_probabilities(self, top_k: int = 20, 
                                     filename: str = "outputs/token_probabilities.png"):
        """
        Visualize the current token probabilities.
        
        Args:
            top_k: Number of top tokens to display
            filename: Output filename
        """
        # Get token probabilities
        probs = self.get_token_probabilities()
        
        # Get top k tokens
        top_indices = np.argsort(probs)[-top_k:][::-1]
        top_probs = probs[top_indices]
        top_tokens = [self.id_to_token.get(idx, f"[UNK-{idx}]") for idx in top_indices]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create horizontal bar chart
        y_pos = np.arange(len(top_tokens))
        ax.barh(y_pos, top_probs, align='center', 
               color=plt.cm.viridis(np.linspace(0, 1, len(top_tokens))))
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_tokens)
        ax.invert_yaxis()  # Highest probability at top
        
        # Add probability values as text
        for i, prob in enumerate(top_probs):
            ax.text(prob + 0.01, i, f"{prob:.4f}", va='center')
        
        # Add labels and title
        ax.set_xlabel('Probability')
        ax.set_title('Top Token Probabilities')
        
        # Save figure
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved token probability visualization to {filename}")
    
    def visualize_phase_space_embedding(self, highlight_tokens: List[str] = None,
                                       filename: str = "outputs/phase_space_embedding.png"):
        """
        Visualize tokens in phase space with semantic clustering.
        
        Args:
            highlight_tokens: List of tokens to highlight
            filename: Output filename
        """
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 12), subplot_kw={'projection': 'polar'})
        
        # Get token positions
        r = np.exp(self.resonator.pos[:self.resonator.n_active, 0])
        theta = self.resonator.pos[:self.resonator.n_active, 1]
        
        # Default colors (by phi-shell proximity)
        phi_units = np.log(r) / np.log(PHI)
        phi_integer = np.round(phi_units)
        phi_distance = np.abs(phi_units - phi_integer)
        
        # Create colormap based on phi-shell
        cmap = plt.cm.viridis
        color_norm = colors.Normalize(vmin=1, vmax=8)
        phi_colors = cmap(color_norm(phi_integer))
        
        # Create size based on field strength
        sizes = 50 * self.resonator.s[:self.resonator.n_active]
        
        # Create scatter plot
        scatter = ax.scatter(theta, r, c=phi_colors, s=sizes, alpha=0.7)
        
        # Highlight specific tokens if provided
        if highlight_tokens:
            highlight_ids = [self.token_to_id.get(token, -1) for token in highlight_tokens]
            highlight_ids = [idx for idx in highlight_ids if idx >= 0]
            
            if highlight_ids:
                highlight_r = r[highlight_ids]
                highlight_theta = theta[highlight_ids]
                
                ax.scatter(highlight_theta, highlight_r, c='red', s=150, 
                          alpha=0.8, edgecolor='white', linewidth=2)
                
                # Add token labels
                for i, idx in enumerate(highlight_ids):
                    ax.text(theta[idx], r[idx], highlight_tokens[i], 
                           fontsize=10, ha='center', va='center',
                           bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
        
        # Add phi-shell circles
        for i in range(1, 9):
            r_i = PHI**i
            ax.plot(np.linspace(0, 2*np.pi, 100), [r_i]*100, 
                   color=cmap(color_norm(i)), linestyle='--', alpha=0.5,
                   label=f'φ^{i} = {r_i:.3f}')
        
        # Add colorbar
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=color_norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, label='φ-Shell')
        cbar.set_ticks(np.arange(1, 9))
        cbar.set_ticklabels([f'φ^{i}' for i in range(1, 9)])
        
        # Add legend for crystallized tokens
        if np.any(self.resonator.froz[:self.resonator.n_active]):
            # Add markers for crystallized tokens
            cryst_ids = np.where(self.resonator.froz[:self.resonator.n_active])[0]
            cryst_r = r[cryst_ids]
            cryst_theta = theta[cryst_ids]
            
            ax.scatter(cryst_theta, cryst_r, marker='*', s=200, 
                      facecolor='none', edgecolor='gold', linewidth=2,
                      label='Crystallized')
            
            ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
        
        # Set title
        ax.set_title('Token Embeddings in Phase Space')
        
        # Save figure
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved phase space embedding visualization to {filename}")
    
    def analyze_sequence_evolution(self, sequence: List[str], 
                                  filename_prefix: str = "outputs/sequence_evolution"):
        """
        Analyze how a sequence evolves through the field over time.
        
        Args:
            sequence: Input sequence to analyze
            filename_prefix: Prefix for output filenames
        """
        # Encode sequence
        token_ids = self.encode_sequence(sequence)
        
        # Analyze trajectory history
        trajectories = self.resonator.trajectory
        
        # Create animation of token evolution (at specific timesteps)
        timesteps = [0, 10, 20, 30, 40]
        
        for t_idx, t in enumerate(timesteps):
            if t < len(trajectories):
                positions = trajectories[t]
                
                # Convert to polar coordinates
                r = np.exp(positions[:self.resonator.n_active, 0])
                theta = positions[:self.resonator.n_active, 1]
                
                # Create figure
                fig, ax = plt.subplots(figsize=(12, 12), subplot_kw={'projection': 'polar'})
                
                # Color tokens by position in sequence
                sequence_pos = np.arange(len(token_ids)) / max(1, len(token_ids) - 1)
                colors_seq = plt.cm.plasma(sequence_pos)
                
                # Create scatter plot
                scatter = ax.scatter(theta, r, c=colors_seq, s=100, alpha=0.7)
                
                # Add token labels for every 5th token
                for i in range(0, len(token_ids), 5):
                    if i < self.resonator.n_active:
                        ax.text(theta[i], r[i], sequence[i], 
                               fontsize=10, ha='center', va='center',
                               bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
                
                # Add phi-shell circles
                for i in range(1, 8):
                    r_i = PHI**i
                    ax.plot(np.linspace(0, 2*np.pi, 100), [r_i]*100, 
                           color=f'C{i}', linestyle='--', alpha=0.3,
                           label=f'φ^{i}' if i == 1 else None)
                
                # Add colorbar for sequence position
                sm = plt.cm.ScalarMappable(cmap=plt.cm.plasma)
                sm.set_array([])
                cbar = plt.colorbar(sm, ax=ax, label='Sequence Position')
                cbar.set_ticks([0, 0.5, 1.0])
                cbar.set_ticklabels(['Start', 'Middle', 'End'])
                
                # Set title
                ax.set_title(f'Sequence Evolution at t={t} (Step {t*self.resonator.cfg.m0**-2:.2f})')
                
                # Save figure
                plt.tight_layout()
                plt.savefig(f"{filename_prefix}_t{t}.png", dpi=300, bbox_inches='tight')
                plt.close()
        
        # Plot phi-shell distribution over time
        if hasattr(self.resonator, 'phi_n_counts'):
            phi_counts = np.array([traj[:self.resonator.n_active, 0] for traj in trajectories])
            
            # Convert to phi units
            phi_units = phi_counts / np.log(PHI)
            
            # Create histogram at different timesteps
            fig, axes = plt.subplots(len(timesteps), 1, figsize=(12, 4*len(timesteps)))
            
            for t_idx, t in enumerate(timesteps):
                if t < len(phi_units):
                    ax = axes[t_idx]
                    
                    # Create histogram
                    bins = np.linspace(0, 8, 33)
                    n, bins, patches = ax.hist(phi_units[t], bins=bins, alpha=0.7, 
                                             color='skyblue', edgecolor='black')
                    
                    # Highlight integer phi values
                    for i in range(1, 8):
                        ax.axvline(x=i, color=f'C{i}', linestyle='--', linewidth=2,
                                 label=f'φ^{i}' if t_idx == 0 else None)
                    
                    # Add labels and title
                    ax.set_xlabel('ln(r) / ln(φ)')
                    ax.set_ylabel('Token Count')
                    ax.set_title(f'Token Distribution at t={t} (Step {t*self.resonator.cfg.m0**-2:.2f})')
                    
                    # Add legend for first plot only
                    if t_idx == 0:
                        ax.legend()
            
            plt.tight_layout()
            plt.savefig(f"{filename_prefix}_phi_distribution.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Saved sequence evolution visualizations to {filename_prefix}_*.png")

def download_nltk_data():
    """Download required NLTK data."""
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        print("Downloading NLTK punkt tokenizer...")
        nltk.download('punkt')
    
    try:
        nltk.data.find('corpora/brown')
    except LookupError:
        print("Downloading NLTK Brown corpus...")
        nltk.download('brown')

def main():
    """Main demo function."""
    print("=== Golden Quantum Wave Language Model Demo ===")
    
    # Download NLTK data if needed
    download_nltk_data()
    
    # Load sample corpus (Brown corpus for demo)
    print("Loading Brown corpus...")
    sentences = brown.sents(categories=['news'])[:100]  # Limit to 100 sentences for demo
    
    # Preprocess (lowercase)
    corpus = [[token.lower() for token in sentence] for sentence in sentences]
    
    # Initialize model
    model = GoldenQuantumLM(vocab_size=2000, field_dim=64, embedding_dim=128)
    
    # Build vocabulary
    model.build_vocabulary(corpus)
    
    # Test with a sample sequence
    sample_sequence = "the quick brown fox jumps over the lazy dog".split()
    print(f"\nEncoding sample sequence: '{' '.join(sample_sequence)}'")
    model.encode_sequence(sample_sequence, evolve_steps=30)
    
    # Visualize token probabilities
    model.visualize_token_probabilities()
    
    # Visualize phase space embedding
    model.visualize_phase_space_embedding(highlight_tokens=sample_sequence)
    
    # Generate a continuation
    print("\nGenerating sequence continuation...")
    generated = model.generate_sequence(
        prompt=sample_sequence[:4],  # "the quick brown fox"
        length=10,
        temperature=0.8
    )
    
    print(f"Generated: '{' '.join(generated)}'")
    
    # Analyze sequence evolution
    print("\nAnalyzing sequence evolution...")
    model.analyze_sequence_evolution(sample_sequence)
    
    print("\nDemo completed successfully!")

if __name__ == "__main__":
    main()