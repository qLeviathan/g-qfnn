#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Golden Quantum Wave - Run All Demos

This script runs all the demonstrations in the GQW package:
1. Phi-twist injection and resonance shell tracking
2. Tau cycle analysis of phi-resonance evolution
3. Language modeling with phi-based dynamics
"""

import os
import time
import sys
import subprocess

def create_output_dirs():
    """Create all necessary output directories"""
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("outputs/gqw", exist_ok=True)
    os.makedirs("outputs/phi_twist", exist_ok=True)
    os.makedirs("outputs/resonance_tau", exist_ok=True)
    os.makedirs("outputs/language_model", exist_ok=True)

def run_command(command, description):
    """Run a command with proper error handling"""
    print(f"\n{'='*80}")
    print(f"RUNNING: {description}")
    print(f"{'='*80}")
    print(f"Command: {command}")
    print()
    
    try:
        # Run the command, capturing output and forwarding it to the console
        process = subprocess.Popen(
            command, 
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True
        )
        
        # Print output in real-time
        for line in process.stdout:
            print(line, end='', flush=True)
        
        # Wait for the process to complete
        process.wait()
        
        # Check if successful
        if process.returncode != 0:
            print(f"\nERROR: Command failed with return code {process.returncode}")
            return False
        
        print(f"\nSUCCESS: Command completed successfully")
        return True
    
    except Exception as e:
        print(f"\nERROR: Exception while running command: {e}")
        return False

def main():
    """Run all demos in sequence"""
    print("=== Golden Quantum Wave - Running All Demos ===")
    
    # Ensure output directories exist
    create_output_dirs()
    
    # Record start time
    start_time = time.time()
    
    # Run each demo with error handling
    demos = [
        {
            "command": "python3 phi_shell_injector.py",
            "description": "Phi-Twist Injection Test"
        },
        {
            "command": "python3 tests.py",
            "description": "Core Tests Suite"
        },
        {
            "command": "python3 resonance_tau.py",
            "description": "Resonance Tau Analysis"
        },
        {
            "command": "python3 language_model.py",
            "description": "Language Modeling Demo"
        }
    ]
    
    # Track successful runs
    success_count = 0
    
    # Run each demo
    for demo in demos:
        if run_command(demo["command"], demo["description"]):
            success_count += 1
    
    # Calculate elapsed time
    elapsed = time.time() - start_time
    
    # Report results
    print(f"\n{'='*80}")
    print(f"SUMMARY: Completed {success_count}/{len(demos)} demos in {elapsed:.1f} seconds")
    print(f"{'='*80}")
    
    if success_count == len(demos):
        print("\nAll demos completed successfully!")
        return 0
    else:
        print(f"\n{len(demos) - success_count} demos failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())