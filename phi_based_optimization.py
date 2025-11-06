import torch
import numpy as np
import matplotlib.pyplot as plt
from tachyonic_field_theory import TachyonicFieldTheory
import os
from functools import partial
import time

class PhiOptimizer:
    """
    Optimization algorithm based on Tachyonic Field Theory physics.
    Uses golden ratio (φ) principles for exploring parameter space with
    Lévy flights, tachyonic transitions, and crystallization dynamics.
    """
    
    def __init__(
        self, 
        objective_fn, 
        param_bounds, 
        n_particles=64, 
        device="cpu",
        maximize=False
    ):
        """
        Initialize the Phi-based optimizer.
        
        Args:
            objective_fn: Function to optimize, should take a tensor of shape [n_particles, n_dims]
                and return tensor of shape [n_particles]
            param_bounds: List of (min, max) tuples for each parameter dimension
            n_particles: Number of particles/tokens to use in the field
            device: Computation device ('cpu' or 'cuda')
            maximize: Whether to maximize (True) or minimize (False) the objective
        """
        self.objective_fn = objective_fn
        self.param_bounds = param_bounds
        self.n_dims = len(param_bounds)
        self.n_particles = n_particles
        self.device = device
        self.maximize = maximize
        
        # Adjustment factor for objective function (1 for min, -1 for max)
        self.obj_factor = -1 if maximize else 1
        
        # Initialize the tachyonic field
        self.field = TachyonicFieldTheory(n_tokens=n_particles, field_dim=self.n_dims, device=device)
        
        # History tracking
        self.best_position = None
        self.best_value = float('inf') * self.obj_factor
        self.position_history = []
        self.value_history = []
        self.best_history = []
        
        # Initialize particles in parameter space
        self._initialize_particles()
    
    def _initialize_particles(self):
        """Initialize particles within the parameter bounds using field dynamics."""
        # Scale log-radius to match parameter space
        self.field.tokens['ell'] = torch.rand(self.n_particles, device=self.device) * 2.0
        self.field.tokens['theta'] = torch.rand(self.n_particles, device=self.device) * 2 * np.pi
        
        # Update mass and other properties
        self.field.tokens['mass'] = self.field.tokens['ell'].clamp(min=1e-5)
        
        # Map field coordinates to parameter space and evaluate
        self._evaluate_particles()
    
    def _map_to_parameters(self):
        """Map the field's log-cylindrical coordinates to parameter space."""
        # Extract field coordinates
        ell = self.field.tokens['ell'].clamp(0, 10)  # Limit range for stability
        theta = self.field.tokens['theta']
        
        # Convert to Cartesian first (for better parameter space coverage)
        r = torch.exp(ell)
        x = r * torch.cos(theta)
        y = r * torch.sin(theta)
        
        # Normalize to [0, 1] using field bounds
        field_min, field_max = -10.0, 10.0  # Arbitrary bounds for field coordinates
        x_norm = (x - field_min) / (field_max - field_min)
        y_norm = (y - field_min) / (field_max - field_min)
        x_norm = x_norm.clamp(0, 1)
        y_norm = y_norm.clamp(0, 1)
        
        # For higher dimensions, use combinations of coordinates
        params = []
        
        # First two dimensions map directly to x, y
        if self.n_dims >= 1:
            bound = self.param_bounds[0]
            params.append(x_norm * (bound[1] - bound[0]) + bound[0])
        
        if self.n_dims >= 2:
            bound = self.param_bounds[1]
            params.append(y_norm * (bound[1] - bound[0]) + bound[0])
        
        # For additional dimensions, use combinations of field properties
        if self.n_dims >= 3:
            for i in range(2, self.n_dims):
                # Use different combinations for each dimension
                if i % 3 == 0:
                    # Use ell directly
                    norm_value = (ell / 10.0).clamp(0, 1)
                elif i % 3 == 1:
                    # Use sin(theta)
                    norm_value = (torch.sin(theta) + 1) / 2
                else:
                    # Use combination
                    norm_value = (torch.cos(theta) * r / 10.0 + 0.5).clamp(0, 1)
                
                bound = self.param_bounds[i]
                params.append(norm_value * (bound[1] - bound[0]) + bound[0])
        
        # Stack parameters into a tensor [n_particles, n_dims]
        return torch.stack(params, dim=1)
    
    def _evaluate_particles(self):
        """Evaluate all particles and update best position found."""
        # Map field coordinates to parameter space
        parameters = self._map_to_parameters()
        
        # Evaluate objective function
        values = self.objective_fn(parameters) * self.obj_factor
        
        # Update best position and value
        best_idx = torch.argmin(values)
        current_best = values[best_idx].item()
        
        if current_best < self.best_value:
            self.best_value = current_best
            self.best_position = parameters[best_idx].clone()
        
        # Update field charges based on objective function values
        # Better solutions get positive charge, worse solutions get negative
        median_value = torch.median(values)
        self.field.tokens['s'] = torch.where(
            values < median_value,
            torch.ones(self.n_particles, device=self.device),
            -torch.ones(self.n_particles, device=self.device)
        )
        
        # Store history
        self.position_history.append(parameters.detach().cpu().numpy())
        self.value_history.append(values.detach().cpu().numpy())
        self.best_history.append(self.best_value * self.obj_factor)  # Store with original sign
        
        return values
    
    def step(self):
        """Perform a single optimization step."""
        # Evolve the field for a few internal steps
        for _ in range(5):  # Multiple field steps per optimization step
            self.field.step()
        
        # Evaluate the new particle positions
        values = self._evaluate_particles()
        
        # Return the best value in this step
        return torch.min(values).item() * self.obj_factor
    
    def optimize(self, n_steps=100, callback=None):
        """
        Run the optimization process.
        
        Args:
            n_steps: Number of optimization steps
            callback: Optional callback function called after each step
                with the optimizer instance
        
        Returns:
            Tuple of (best_position, best_value)
        """
        for step in range(n_steps):
            current_best = self.step()
            
            if callback:
                callback(self, step, current_best)
        
        # Return best position and value (with original sign for maximization)
        return self.best_position.cpu().numpy(), self.best_value * self.obj_factor

    def plot_convergence(self, save_path=None):
        """Plot the convergence history of the optimization."""
        plt.figure(figsize=(10, 6))
        plt.plot(self.best_history, 'b-', linewidth=2)
        plt.title('Optimization Convergence History')
        plt.xlabel('Step')
        plt.ylabel('Best Objective Value')
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def plot_search_trajectory(self, dims=(0, 1), save_path=None):
        """
        Plot the search trajectory in parameter space for selected dimensions.
        
        Args:
            dims: Tuple of two dimension indices to plot
            save_path: Path to save the plot or None to display
        """
        if self.n_dims < 2:
            print("Need at least 2 dimensions to plot trajectory")
            return
        
        if max(dims) >= self.n_dims:
            print(f"Selected dimensions {dims} exceed parameter dimensions {self.n_dims}")
            return
        
        # Extract trajectory for selected dimensions
        x_idx, y_idx = dims
        trajectory = np.array(self.position_history)
        
        plt.figure(figsize=(10, 8))
        
        # Plot particles at different steps with alpha fade
        steps_to_show = min(10, len(trajectory))
        step_indices = np.linspace(0, len(trajectory)-1, steps_to_show, dtype=int)
        
        for i, step_idx in enumerate(step_indices):
            alpha = 0.1 + 0.8 * (i / (steps_to_show - 1)) if steps_to_show > 1 else 0.9
            plt.scatter(
                trajectory[step_idx, :, x_idx],
                trajectory[step_idx, :, y_idx],
                alpha=alpha,
                s=20,
                label=f"Step {step_idx}" if i % 3 == 0 else None
            )
        
        # Plot best position
        best_pos = self.best_position.cpu().numpy()
        plt.scatter(
            best_pos[x_idx],
            best_pos[y_idx],
            color='red',
            s=100,
            marker='*',
            label="Best position"
        )
        
        # Add parameter bounds
        plt.xlim(self.param_bounds[x_idx])
        plt.ylim(self.param_bounds[y_idx])
        
        plt.title(f"Search Trajectory (Dimensions {x_idx} and {y_idx})")
        plt.xlabel(f"Parameter {x_idx}")
        plt.ylabel(f"Parameter {y_idx}")
        plt.grid(True)
        plt.legend()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()


# Demo optimization problems

def rosenbrock(x):
    """
    Rosenbrock function (banana function)
    Global minimum at (1, 1, ..., 1)
    """
    result = 0
    for i in range(x.shape[1] - 1):
        result = result + 100 * (x[:, i+1] - x[:, i]**2)**2 + (x[:, i] - 1)**2
    return result

def himmelblau(x):
    """
    Himmelblau function
    Has four local minima at:
    (3.0, 2.0), (-2.805118, 3.131312), (-3.779310, -3.283186), (3.584428, -1.848126)
    """
    return (x[:, 0]**2 + x[:, 1] - 11)**2 + (x[:, 0] + x[:, 1]**2 - 7)**2

def rastrigin(x):
    """
    Rastrigin function
    Highly multimodal function with many local minima
    Global minimum at (0, 0, ..., 0)
    """
    n = x.shape[1]
    A = 10
    result = A * n
    for i in range(n):
        result = result + (x[:, i]**2 - A * torch.cos(2 * np.pi * x[:, i]))
    return result

def ackley(x):
    """
    Ackley function
    Highly multimodal function with many local minima
    Global minimum at (0, 0, ..., 0)
    """
    a, b, c = 20, 0.2, 2*np.pi
    n = x.shape[1]
    
    sum1 = torch.sum(x**2, dim=1)
    sum2 = torch.sum(torch.cos(c * x), dim=1)
    
    term1 = -a * torch.exp(-b * torch.sqrt(sum1 / n))
    term2 = -torch.exp(sum2 / n)
    
    return term1 + term2 + a + np.e

def levy(x):
    """
    Levy function
    Multimodal function with many local minima
    Global minimum at (1, 1, ..., 1)
    """
    n = x.shape[1]
    
    w = 1 + (x - 1) / 4
    
    term1 = torch.sin(np.pi * w[:, 0])**2
    
    term2 = torch.sum(((w[:, :-1] - 1)**2) * (1 + 10 * torch.sin(np.pi * w[:, :-1] + 1)**2), dim=1)
    
    term3 = (w[:, -1] - 1)**2 * (1 + torch.sin(2 * np.pi * w[:, -1])**2)
    
    return term1 + term2 + term3

def run_optimization_demo():
    """Run demonstration of the Phi-based optimizer on test functions."""
    output_dir = os.path.join(os.getcwd(), "output")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print("=" * 50)
    print("PHI-BASED OPTIMIZATION DEMO")
    print("=" * 50)
    
    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Set up test functions with different dimensions
    test_functions = [
        {
            "name": "Rosenbrock 2D",
            "function": rosenbrock,
            "bounds": [(-5, 10), (-5, 10)],
            "global_min": [1.0, 1.0],
            "min_value": 0.0
        },
        {
            "name": "Himmelblau",
            "function": himmelblau,
            "bounds": [(-6, 6), (-6, 6)],
            "global_min": [3.0, 2.0],  # One of four minima
            "min_value": 0.0
        },
        {
            "name": "Rastrigin 3D",
            "function": rastrigin,
            "bounds": [(-5.12, 5.12), (-5.12, 5.12), (-5.12, 5.12)],
            "global_min": [0.0, 0.0, 0.0],
            "min_value": 0.0
        },
        {
            "name": "Ackley 4D",
            "function": ackley,
            "bounds": [(-32.768, 32.768), (-32.768, 32.768), 
                       (-32.768, 32.768), (-32.768, 32.768)],
            "global_min": [0.0, 0.0, 0.0, 0.0],
            "min_value": 0.0
        }
    ]
    
    optimization_results = []
    
    # Progress callback function
    def progress_callback(optimizer, step, current_best):
        if step % 10 == 0:
            print(f"Step {step}: Best value = {current_best:.6f}")
    
    # Run optimization for each test function
    for test_fn in test_functions:
        print(f"\nOptimizing: {test_fn['name']}")
        print("-" * 40)
        
        fn_name = test_fn['name'].lower().replace(' ', '_')
        n_dims = len(test_fn['bounds'])
        
        # Create optimizer
        optimizer = PhiOptimizer(
            objective_fn=test_fn['function'],
            param_bounds=test_fn['bounds'],
            n_particles=32 * n_dims,  # Scale particles with dimensionality
            device=device
        )
        
        # Run optimization
        print(f"Starting optimization with {optimizer.n_particles} particles in {n_dims}D space")
        start_time = time.time()
        
        # More iterations for higher dimensions
        n_steps = 100 * n_dims
        best_pos, best_val = optimizer.optimize(n_steps=n_steps, callback=progress_callback)
        
        elapsed = time.time() - start_time
        print(f"Optimization completed in {elapsed:.2f} seconds")
        
        # Print results
        print(f"Best value found: {best_val:.8f}")
        print(f"Best position: {best_pos}")
        print(f"True minimum: {test_fn['min_value']}")
        print(f"True position: {test_fn['global_min']}")
        
        # Calculate error
        position_error = np.linalg.norm(best_pos - np.array(test_fn['global_min'][:n_dims]))
        value_error = abs(best_val - test_fn['min_value'])
        print(f"Position error: {position_error:.8f}")
        print(f"Value error: {value_error:.8f}")
        
        # Save convergence plot
        optimizer.plot_convergence(
            save_path=os.path.join(output_dir, f"phi_opt_{fn_name}_convergence.png")
        )
        
        # Save search trajectory plot if 2D or higher
        if n_dims >= 2:
            optimizer.plot_search_trajectory(
                dims=(0, 1),
                save_path=os.path.join(output_dir, f"phi_opt_{fn_name}_trajectory.png")
            )
        
        # Save results
        optimization_results.append({
            'name': test_fn['name'],
            'best_value': best_val,
            'best_position': best_pos,
            'position_error': position_error,
            'value_error': value_error,
            'n_dims': n_dims,
            'n_steps': n_steps,
            'time': elapsed
        })
    
    # Create comparison table
    print("\n" + "=" * 50)
    print("OPTIMIZATION RESULTS SUMMARY")
    print("=" * 50)
    print(f"{'Function':<15} {'Dimensions':<12} {'Best Value':<15} {'Value Error':<15} {'Position Error':<15} {'Time (s)':<10}")
    print("-" * 80)
    
    for result in optimization_results:
        print(f"{result['name']:<15} {result['n_dims']:<12} {result['best_value']:<15.6f} {result['value_error']:<15.6f} {result['position_error']:<15.6f} {result['time']:<10.2f}")
    
    # Create visual comparison
    plt.figure(figsize=(12, 8))
    
    # Compare position errors
    plt.subplot(2, 1, 1)
    names = [r['name'] for r in optimization_results]
    pos_errors = [r['position_error'] for r in optimization_results]
    
    plt.bar(names, pos_errors, color='skyblue')
    plt.yscale('log')  # Log scale to show different magnitudes
    plt.title('Position Error Comparison')
    plt.ylabel('Position Error (log scale)')
    plt.xticks(rotation=45, ha='right')
    
    # Compare optimization time per dimension
    plt.subplot(2, 1, 2)
    time_per_dim = [r['time'] / r['n_dims'] for r in optimization_results]
    
    plt.bar(names, time_per_dim, color='salmon')
    plt.title('Optimization Time per Dimension')
    plt.ylabel('Time (seconds) / Dimension')
    plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "phi_optimization_comparison.png"), dpi=300)
    plt.close()
    
    print("\nDemo completed. All results saved to output directory.")

if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run the optimization demo
    run_optimization_demo()