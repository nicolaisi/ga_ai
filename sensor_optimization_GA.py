#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Sensor Optimization for Hydrogen Safety in Underground Parking Garage
Using Genetic Algorithm with CFD Data

This code implements CFD and GA of the Digital Twin methodology:
- Generates synthetic CFD data (or loads the real CFD data)
- Visualizes CFD results at time intervals
- Optimizes sensor placement using GA to maximize fitness
- Outputs the GA performance and optimal sensor configuration

 
Details: Integrated CFD NetCDF Data Processing for Sensor Optimization
Reads real CFD results from multiple scenarios and prepares them for GA optimization

Pipeline:
1. Read directory structure: cfd_data/ach3m30p1/, cfd_data/ach3m50p1/, etc.
2. Each scenario folder contains: visout00001.nc - visout000xx.nc (xx timesteps)
3. Extract steady-state (last timestep) and time series concentration fields
4. Create scenario dictionaries compatible with GA module
5. Save to HDF5 and CSV for inspection

Folder structure:
cfd_data/
├── ach3m30p1/          (ACH=3, mass flow=30g/s, position 1)
│   ├── visout00001.nc  (timestep 1)
│   ├── visout00002.nc  (timestep 2)
│   ├── ...
│   └── visout000xx.nc  (timestep xx, STEADY STATE)
├── ach3m50p1/
│   ├── visout00001.nc
│   ├── ...
│   └── visout000xx.nc
├── ach6m30p1/
└── ...
 
"""

import os
# Fix Windows threadpoolctl error with MKL/OpenMP
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import sys
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from deap import base, creator, tools
import random
import pickle
import json
import h5py
import os
import xarray as xr
import glob
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from sklearn.model_selection import train_test_split 
import time as _time
import warnings
warnings.filterwarnings('ignore')
from comparison_logger import save_comparison_metrics as _save_cmp

# Create output directories
os.makedirs('output', exist_ok=True)
os.makedirs('output/cfd_visualizations', exist_ok=True)
os.makedirs('output/data', exist_ok=True)
os.makedirs('output/fig', exist_ok=True)

# Runtime geometric radius used by coverage heuristics (calibrated from CFD in main()).
GEOMETRIC_DETECTION_RADIUS = 8.0


def start_terminal_logging(log_path: str = "output/logs/terminal.log") -> str:
    """Simple terminal logging: keep console output and also save to a file."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8")

    class _Tee:
        def __init__(self, console_stream, file_stream):
            self.console_stream = console_stream
            self.file_stream = file_stream

        def write(self, data):
            self.console_stream.write(data)
            self.file_stream.write(data)

        def flush(self):
            self.console_stream.flush()
            self.file_stream.flush()

    sys.stdout = _Tee(sys.stdout, log_file)
    sys.stderr = _Tee(sys.stderr, log_file)
    print(f" -- Terminal log enabled: {os.path.abspath(log_path)}")
    return log_path

# ============================================================================
# PART 1: CFD NetCDF LOADER
# ============================================================================

class CFDNetCDFLoader:
    """Load CFD data from NetCDF files"""
    
    @staticmethod
    def load_single_nc_file(filepath: str) -> Tuple[np.ndarray, xr.DataArray, Dict]:
        """
        Load a single NetCDF file and extract coordinates and concentration
        
        Args:
            filepath: Path to .nc file
            
        Returns:
            Tuple of (concentration_3d_array, xr_dataarray_with_coords, coord_dict)
        """
        # print(f" Loading: {Path(filepath).name}")
        
        ds = xr.open_dataset(filepath, engine="h5netcdf")
        
        # Get concentration variable
        conc_var = 'vf_h2'
        if conc_var not in ds:
            print(f" Variable '{conc_var}' not found. Available: {list(ds.data_vars)}")
            return None, None, None
        
        conc_data = ds[conc_var]
        
        # Get mesh coordinates
        if 'mesh' not in ds:
            print("'mesh' not found in dataset")
            return None, None, None
        
        mesh = ds['mesh']
        
        # Extract coordinate arrays from mesh
        x_all = mesh.isel({mesh.dims[-1]: 0}).values
        y_all = mesh.isel({mesh.dims[-1]: 1}).values
        z_all = mesh.isel({mesh.dims[-1]: 2}).values
        
        x_unique = np.unique(x_all)
        y_unique = np.unique(y_all)
        z_unique = np.unique(z_all)
        
        # Assign coordinates correctly
        conc_dims = conc_data.dims
        conc_shape = conc_data.shape
        
        coords_to_assign = {}
        coord_arrays = [x_unique, y_unique, z_unique]
        coord_sizes = [len(x_unique), len(y_unique), len(z_unique)]
        
        for dim_name, dim_size in zip(conc_dims, conc_shape):
            matched_coord = None
            
            # Try exact match
            for coord_array, coord_size in zip(coord_arrays, coord_sizes):
                if dim_size == coord_size:
                    matched_coord = coord_array
                    break
                elif abs(dim_size - coord_size) == 1:
                    if coord_size > dim_size:
                        matched_coord = coord_array[:dim_size]
                    else:
                        matched_coord = coord_array
                    break
            
            # Fallback to closest match
            if matched_coord is None:
                size_diffs = [abs(dim_size - cs) for cs in coord_sizes]
                closest_idx = np.argmin(size_diffs)
                coord_array = coord_arrays[closest_idx]
                matched_coord = coord_array[:dim_size] if len(coord_array) > dim_size else coord_array
            
            coords_to_assign[dim_name] = matched_coord
        
        # Assign coordinates
        conc_with_coords = conc_data.assign_coords(coords_to_assign)
        
        # Create coordinate dictionary
        coord_dict = {
            'x': x_unique,
            'y': y_unique,
            'z': z_unique
        }
        
        ds.close()
        
        return conc_data.values, conc_with_coords, coord_dict

# ============================================================================
# PART 2: SCENARIO BUILDER FROM CFD DATA
# ============================================================================

class CFDScenarioBuilder:
    """Build scenario dictionaries from CFD NetCDF files"""
    
    def __init__(self, cfd_data_dir: str = 'cfd_data'):
        """
        Initialize scenario builder
        
        Args:
            cfd_data_dir: Root directory containing scenario folders
        """
        self.cfd_data_dir = Path(cfd_data_dir)
        self.scenarios = []
        self.metadata_list = []
        
    def parse_scenario_name(self, folder_name: str) -> Dict:
        """
        Parse scenario folder name to extract parameters
        
        Example: "ach3m30p1" -> ACH=3, mass_flow=30 g/s, position=1
        Format: ach{ach}m{mass_flow}p{position}
        
        Args:
            folder_name: Scenario folder name
            
        Returns:
            Dictionary with parsed parameters
        """
        try:
            # Remove leading/trailing whitespace
            folder_name = folder_name.strip()
            
            # Parse: ach{ach}m{mass_flow}p{position}
            import re
            pattern = r'ach(\d+(?:\.\d+)?)m(\d+(?:\.\d+)?)p(\d+)'
            match = re.match(pattern, folder_name)
            
            if match:
                ach = float(match.group(1))
                mass_flow = float(match.group(2))
                position = int(match.group(3))
                
                return {
                    'ventilation_ach': ach,
                    'leak_rate': mass_flow,
                    'position': position,
                    'folder_name': folder_name
                }
            else:
                print(f" Could not parse folder name: {folder_name}")
                print(f" Expected format: ach{{ACH}}m{{leak_rate}}p{{position}}")
                return None
                
        except Exception as e:
            print(f" Error parsing folder name '{folder_name}': {str(e)}")
            return None
    
    def get_leak_location_from_position(self, position: int) -> Tuple[float, float, float]:
        """
        Map position number to physical leak location
        
        Define your leak positions here based on your CFD setup
        """
        leak_positions = {
            1: (2.0, 2.0, 0.5),      # Corner 1
            2: (2.0, 28.0, 0.5),     # Corner 2
            3: (48.0, 28.0, 0.5),    # Corner 3
            4: (48.0, 2.0, 0.5),     # Corner 4
            5: (2.5, 15.0, 0.5),     # Wall middle
            6: (48.0, 15.0, 0.5),    # Wall middle
            7: (25.0, 27.5, 0.5),    # Wall middle
            8: (25.0, 2.0, 0.5),     # Wall middle
            9: (15.0, 17.5, 0.5),    # Mid-row
            10: (30.0, 17.5, 0.5),   # Mid-row
            11: (20.0, 12.5, 0.5),   # Mid-row
            12: (35.0, 12.5, 0.5),   # Mid-row
        }
        
        return leak_positions.get(position, (25.0, 15.0, 0.5))  # Default center
    
    def load_scenario_timeseries(self, scenario_folder: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict], Optional[xr.DataArray]]:
        """
        Load all timesteps for a scenario and build concentration arrays
        
        Args:
            scenario_folder: Path to scenario folder containing visout*.nc files
            
        Returns:
            Tuple of (concentration_field_steady_state, concentration_timeseries_4d, grid_coords, conc_xr_t0)
        """
        # Get all NetCDF files in the folder
        nc_files = sorted(glob.glob(str(scenario_folder / 'visout*.nc')))
        
        if len(nc_files) == 0:
            print(f"      No NetCDF files found in {scenario_folder}")
            return None, None, None, None
        
        print(f"    Found {len(nc_files)} timesteps")
        
        # Load first file to get grid information
        conc_array_t0, conc_xr_t0, coord_dict = CFDNetCDFLoader.load_single_nc_file(nc_files[0])
        
        if conc_array_t0 is None:
            print(f" Failed to load first timestep")
            return None, None, None, None
        
        # Initialize arrays - match grid size to actual concentration data shape
        nx, ny, nz = conc_array_t0.shape
        n_timesteps = len(nc_files)
        
        # Trim coordinate arrays to match data shape
        coord_dict['x'] = coord_dict['x'][:nx]
        coord_dict['y'] = coord_dict['y'][:ny]
        coord_dict['z'] = coord_dict['z'][:nz]
        
        concentration_timeseries = np.zeros((nx, ny, nz, n_timesteps))
        
        # Load all timesteps
        for t_idx, nc_file in enumerate(nc_files):
            conc_array, _, _ = CFDNetCDFLoader.load_single_nc_file(nc_file)
            
            if conc_array is not None:
                concentration_timeseries[:, :, :, t_idx] = conc_array
                if (t_idx + 1) % 60 == 0 or t_idx == 0:
                    print(f"      Timestep {t_idx + 1}/{n_timesteps}: min={np.min(conc_array):.0f}, max={np.max(conc_array):.0f} ")
            else:
                print(f"        Failed to load timestep {t_idx + 1}")
        
        # Steady state is the last timestep
        concentration_steady_state = concentration_timeseries[:, :, :, -1]
        
        return concentration_steady_state, concentration_timeseries, coord_dict, conc_xr_t0
    
    def process_all_scenarios(self) -> List[Dict]:
        """
        Process all scenario folders and create scenario dictionaries
        
        Returns:
            List of scenario dictionaries
        """
        print(f"\n{'='*70}")
        print(" PROCESSING CFD SCENARIOS")
        print(f"{'='*70}\n")
        
        # Get all scenario folders
        scenario_folders = sorted([d for d in self.cfd_data_dir.iterdir() if d.is_dir()])
        
        if len(scenario_folders) == 0:
            print(f"  No scenario folders found in {self.cfd_data_dir}")
            print(f"  Expected structure: {self.cfd_data_dir}/ach3m30p1/, etc.")
            return []
        
        print(f"Found {len(scenario_folders)} scenario folders\n")
        
        scenario_id = 0
        
        for folder_idx, scenario_folder in enumerate(scenario_folders):
            folder_name = scenario_folder.name
            print(f"[{folder_idx + 1}/{len(scenario_folders)}] Processing: {folder_name}")
            
            # Parse scenario parameters
            params = self.parse_scenario_name(folder_name)
            if params is None:
                print(f"     Skipping folder: could not parse parameters")
                continue
            
            # Load concentration data
            C_steady, C_timeseries, coords, conc_xr_t0 = self.load_scenario_timeseries(scenario_folder)
            
            if C_steady is None:
                print(f"     Skipping folder: could not load concentration data")
                continue
            
            # Get leak location from position
            leak_location = self.get_leak_location_from_position(params['position'])
            
            # Create scenario dictionary
            scenario = {
                'id': scenario_id,
                'folder': folder_name,
                'leak_location': leak_location,
                'leak_rate': params['leak_rate'],
                'ventilation_ach': params['ventilation_ach'],
                'position': params['position'],
                'grid': {
                    'x': coords['x'],
                    'y': coords['y'],
                    'z': coords['z']
                },
                'concentration_field': C_steady,              # Shape: (nx, ny, nz)
                'concentration_timeseries': C_timeseries,    # Shape: (nx, ny, nz, timesteps)
            }
            
            self.scenarios.append(scenario)
            
            # Create metadata entry
            self.metadata_list.append({
                'scenario_id': scenario_id,
                'folder': folder_name,
                'leak_x': leak_location[0],
                'leak_y': leak_location[1],
                'leak_z': leak_location[2],
                'leak_rate_g_per_s': params['leak_rate'],
                'ventilation_ach': params['ventilation_ach'],
                'position': params['position'],
                'max_concentration': np.max(C_steady),
                'min_concentration': np.min(C_steady),
                'grid_nx': C_steady.shape[0],
                'grid_ny': C_steady.shape[1],
                'grid_nz': C_steady.shape[2],
                'n_timesteps': C_timeseries.shape[3]
            })
            
            print(f"     -- Scenario {scenario_id+1} loaded successfully")
            print(f"      Grid: {C_steady.shape}, Timesteps: {C_timeseries.shape[3]}")
            print(f"      Concentration range: {np.min(C_steady):.3f} - {np.max(C_steady):.3f} ")
            
            # Create xarray for steady state
            conc_da_steady = conc_xr_t0.copy(data=C_steady)
            
            save_dir = Path('output/cfd_visualizations')
            # Plot 2D slices for steady state
            self.plot_2d_slices(conc_da_steady, save_dir=save_dir, save_name=folder_name)
            
            # Plot time series evolution (NEW!)
            self.plot_2d_topview_timeseries(
                C_timeseries, coords, 
                save_dir=save_dir, 
                save_name=folder_name,
                timesteps=[5, 15, 30, 40, 50, 60],
                z_slice_index=-1  # -1 for ceiling, 0 for floor, len//2 for middle
            )            
                    

            print()
            
            scenario_id += 1
        
        print(f"\n -- Successfully loaded {len(self.scenarios)} scenarios")
        return self.scenarios
    
    def save_metadata_csv(self, output_file: str = 'output/data/cfd_scenario_metadata.csv'):
        """Save scenario metadata to CSV"""
        df = pd.DataFrame(self.metadata_list)
        df.to_csv(output_file, index=False)
        print(f"\n -- Metadata saved to {output_file}")
        return df
    
    def save_to_hdf5(self, output_file: str = 'output/data/cfd_scenarios.h5'):
        """Save scenarios to HDF5 for efficient storage"""
        print(f"\nSaving scenarios to HDF5: {output_file}\n")
        
        with h5py.File(output_file, 'w') as f:
            grp_scenarios = f.create_group('scenarios')
            
            # Save grid from first scenario
            if len(self.scenarios) > 0:
                grp_grid = f.create_group('grid')
                grp_grid.create_dataset('x', data=self.scenarios[0]['grid']['x'])
                grp_grid.create_dataset('y', data=self.scenarios[0]['grid']['y'])
                grp_grid.create_dataset('z', data=self.scenarios[0]['grid']['z'])
            
            # Save each scenario
            for i, scenario in enumerate(self.scenarios):
                print(f"  [{i+1}/{len(self.scenarios)}] Saving scenario {scenario['id']}: {scenario['folder']}")
                
                grp_sc = grp_scenarios.create_group(f"scenario_{scenario['id']}")
                
                # Metadata as attributes
                grp_sc.attrs['id'] = scenario['id']
                grp_sc.attrs['folder'] = scenario['folder']
                grp_sc.attrs['leak_location'] = scenario['leak_location']
                grp_sc.attrs['leak_rate'] = scenario['leak_rate']
                grp_sc.attrs['ventilation_ach'] = scenario['ventilation_ach']
                grp_sc.attrs['position'] = scenario['position']
                
                # Concentration fields (compressed)
                grp_sc.create_dataset(
                    'concentration_field',
                    data=scenario['concentration_field'],
                    compression='gzip',
                    compression_opts=4
                )
                
                grp_sc.create_dataset(
                    'concentration_timeseries',
                    data=scenario['concentration_timeseries'],
                    compression='gzip',
                    compression_opts=4
                )
        
        file_size = os.path.getsize(output_file) / (1024**2)
        print(f"\n -- HDF5 file saved: {output_file} ({file_size:.2f} MB)")

    # ============================================================================
    # PLOTTING FUNCTION
    # ============================================================================
    
    def plot_2d_slices(self, conc_da, save_dir='plots', save_name=None):
        """Plot 2D slices using the correct physical coordinate assignment"""
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True, parents=True)
        
        # Get all coordinates
        coords_info = {}
        for dim in conc_da.dims:
            coord_vals = conc_da.coords[dim].values
            coord_range = coord_vals.max() - coord_vals.min()
            coords_info[dim] = {
                'coord': conc_da.coords[dim],
                'range': coord_range,
                'min': coord_vals.min(),
                'max': coord_vals.max(),
                'size': len(coord_vals)
            }
            print(f"{dim}: range={coord_range:.2f}, span=({coord_vals.min():.2f}, {coord_vals.max():.2f})")
        
        # PHYSICAL ASSIGNMENT (based on typical CFD convention and your data):
        # Assuming largest range = X (length), medium = Y (width), smallest = Z (height)
        
        # Sort by coordinate range (largest to smallest)
        sorted_dims = sorted(coords_info.items(), key=lambda x: x[1]['range'], reverse=True)
        
        # Assign based on physical meaning:
        x_dim, x_info = sorted_dims[0]   # Largest range = X (length)
        y_dim, y_info = sorted_dims[1]   # Medium range = Y (width)
        z_dim, z_info = sorted_dims[2]   # Smallest range = Z (height)
        
        x_coord = x_info['coord']
        y_coord = y_info['coord']
        z_coord = z_info['coord']
        
        print(f"\nPhysical coordinate assignment:")
        print(f"  X (length): {x_dim} → range {x_info['min']:.2f} to {x_info['max']:.2f}")
        print(f"  Y (width):  {y_dim} → range {y_info['min']:.2f} to {y_info['max']:.2f}")
        print(f"  Z (height): {z_dim} → range {z_info['min']:.2f} to {z_info['max']:.2f}")
        
        # Mid indices(positon of slices)
        x_mid = len(x_coord) // 2
        y_mid = len(y_coord) // 2
        z_mid = len(z_coord) -1 # // 2
        
        # Create plots
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # XY plane (at mid Z) - horizontal slice
        data_xy = conc_da.isel({z_dim: z_mid})
        # data_xy dimensions: should be [x_dim, y_dim] or [y_dim, x_dim]
        # We need to ensure proper orientation for plotting
        
        # Check the actual dimensions of the XY slice
        xy_dims = data_xy.dims
        print(f"XY slice dimensions: {xy_dims}")
        
        if xy_dims == (x_dim, y_dim):
            # Data is [X, Y] - need to transpose for contourf(x, y, Z) where Z[Y, X]
            im1 = axes[0].contourf(x_coord, y_coord, data_xy.T, levels=50, cmap='jet')
            print("data_xy is transposed")
        elif xy_dims == (y_dim, x_dim):
            # Data is [Y, X] - perfect for contourf(x, y, Z)
            im1 = axes[0].contourf(x_coord, y_coord, data_xy, levels=50, cmap='jet')
        else:
            # Fallback - assume current order
            im1 = axes[0].contourf(x_coord, y_coord, data_xy, levels=50, cmap='jet')
        
        axes[0].set_xlabel('X (m) - Length')
        axes[0].set_ylabel('Y (m) - Width')
        axes[0].set_title(f'XY Plane (Horizontal) at Z={z_coord[z_mid].item():.2f}')
        plt.colorbar(im1, ax=axes[0])
        
        # XZ plane (at mid Y) - longitudinal vertical slice
        data_xz = conc_da.isel({y_dim: y_mid})
        xz_dims = data_xz.dims
        print(f"XZ slice dimensions: {xz_dims}")
        
        if xz_dims == (x_dim, z_dim):
            im2 = axes[1].contourf(x_coord, z_coord, data_xz.T, levels=50, cmap='jet')
            print("data_xz is transposed")
        elif xz_dims == (z_dim, x_dim):
            im2 = axes[1].contourf(x_coord, z_coord, data_xz, levels=50, cmap='jet')
        else:
            im2 = axes[1].contourf(x_coord, z_coord, data_xz, levels=50, cmap='jet')
        
        axes[1].set_xlabel('X (m) - Length')
        axes[1].set_ylabel('Z (m) - Height')
        axes[1].set_title(f'XZ Plane (Longitudinal) at Y={y_coord[y_mid].item():.2f}')
        plt.colorbar(im2, ax=axes[1])
        
        # YZ plane (at mid X) - transverse vertical slice  
        data_yz = conc_da.isel({x_dim: x_mid})
        yz_dims = data_yz.dims
        print(f"YZ slice dimensions: {yz_dims}")
        
        if yz_dims == (y_dim, z_dim):
            im3 = axes[2].contourf(y_coord, z_coord, data_yz.T, levels=50, cmap='jet')
            print("data_yz is transposed")
        elif yz_dims == (z_dim, y_dim):
            im3 = axes[2].contourf(y_coord, z_coord, data_yz, levels=50, cmap='jet')
        else:
            im3 = axes[2].contourf(y_coord, z_coord, data_yz, levels=50, cmap='jet')
        
        axes[2].set_xlabel('Y (m) - Width')
        axes[2].set_ylabel('Z (m) - Height')
        axes[2].set_title(f'YZ Plane (Transverse) at X={x_coord[x_mid].item():.2f}')
        plt.colorbar(im3, ax=axes[2])
        
        plt.suptitle(f'H₂ Concentration - at last timestep')
        plt.tight_layout()
        
        if save_name:
            filename = f'2d_slices_{save_name}.png'
        else:
            filename = '2d_slices_physical_coordinates.png'
        
        plt.savefig(save_dir / filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(" -- 2D slices saved with correct physical coordinates")
    
    
    #============================================================================        
    def plot_2d_topview_timeseries(self, conc_timeseries, coords, save_dir='plots', save_name=None, 
                                   timesteps=[5, 15, 30, 40, 50, 60], z_slice_index=-1):
        """
        Plot 2D top-view (XY plane) concentration at multiple timesteps
        
        Args:
            conc_timeseries: 4D array (nx, ny, nz, timesteps) of concentration data
            coords: Dictionary with 'x', 'y', 'z' coordinate arrays
            save_dir: Directory to save plots
            save_name: Base name for saved file
            timesteps: List of timestep indices to plot (e.g., [5, 15, 30, 40, 50, 60])
            z_slice_index: Which z-level to slice (-1 for ceiling, 0 for floor, len//2 for middle)
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True, parents=True)
        
        # Get coordinates
        x_coord = coords['x']
        y_coord = coords['y']
        z_coord = coords['z']
        
        # Determine z-slice position
        if z_slice_index == -1:
            z_idx = len(z_coord) - 1  # Ceiling
            z_label = "ceiling"
        elif z_slice_index == 0:
            z_idx = 0  # Floor
            z_label = "floor"
        else:
            z_idx = z_slice_index
            z_label = f"z={z_coord[z_idx]:.2f}m"
        
        z_value = z_coord[z_idx]
        
        # Filter timesteps that exist
        max_timesteps = conc_timeseries.shape[3]
        valid_timesteps = [t for t in timesteps if t < max_timesteps]
        
        if not valid_timesteps:
            print(f"  Warning: No valid timesteps. Max available: {max_timesteps-1}")
            return
        
        n_plots = len(valid_timesteps)
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 9))
        axes = axes.flatten()
        
        # Find global min/max for consistent colorbar
        vmin = np.min(conc_timeseries[:, :, z_idx, valid_timesteps])
        vmax = np.max(conc_timeseries[:, :, z_idx, valid_timesteps])
        
        print(f"\n  Plotting top-view time series at {z_label}:")
        print(f"  Concentration range: {vmin:.3f} - {vmax:.3f}")
        
        for i, t in enumerate(valid_timesteps):
            ax = axes[i]
            
            # Extract XY slice at timestep t
            data_xy = conc_timeseries[:, :, z_idx, t]
            
            # Create meshgrid for plotting
            X, Y = np.meshgrid(x_coord, y_coord, indexing='ij')
            
            # Plot contour
            im = ax.contourf(X, Y, data_xy, levels=50, cmap='jet', vmin=vmin, vmax=vmax)
            
            # Add contour lines for better readability
            contour = ax.contour(X, Y, data_xy, levels=10, colors='black', 
                                linewidths=0.5, alpha=0.3)
            
            ax.set_xlabel('X (m) - Length', fontsize=10)
            ax.set_ylabel('Y (m) - Width', fontsize=10)
            ax.set_title(f'Time = {t} s', fontsize=10)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.2)
            
            # Add max concentration annotation
            max_conc = np.max(data_xy)
            max_idx = np.unravel_index(np.argmax(data_xy), data_xy.shape)
            max_x = x_coord[max_idx[0]]
            max_y = y_coord[max_idx[1]]
            
            ax.plot(max_x, max_y, 'w*', markersize=10, markeredgecolor='black', 
                   markeredgewidth=0.5, label=f'Max: {max_conc:.3f}')
            ax.legend(loc='best', fontsize=8)
        
        # Hide unused subplots
        for i in range(n_plots, len(axes)):
            axes[i].axis('off')
        
        # Add title first
        plt.suptitle(f'H₂ Volume Fraction Evolution - Top View ({z_label})', 
                    fontsize=14, fontweight='bold', y=0.96)
        
        # Add shared colorbar just under the title
        # Create axis for colorbar at the top
        cbar_ax = fig.add_axes([0.15, 0.92, 0.7, 0.02])  # [left, bottom, width, height]
        # cbar = fig.colorbar(im, cax=cbar_ax, orientation='horizontal')
        # cbar.set_label('H₂ Concentration', fontsize=12, fontweight='bold')
                
        # FIX: Use ScalarMappable with explicit global vmin/vmax to decouple from last im
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        norm = Normalize(vmin=vmin, vmax=vmax)
        sm = ScalarMappable(norm=norm, cmap='jet')
        cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
        cbar.set_label('H₂ Volume Fraction', fontsize=12, fontweight='bold')
        
        plt.tight_layout(rect=[0, 0, 1, 0.94])  # Leave space at top for title and colorbar        

        if save_name:
            filename = f'2d_topview_timeseries_{save_name}.png'
        else:
            filename = '2d_topview_timeseries.png'
        
        plt.savefig(save_dir / filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   Top-view time series saved: {save_dir / filename}")

    def plot_ceiling_comparison_by_position(self, scenarios, save_dir='output/fig', 
                                            ach=6, leak_rate=50, positions=[3, 6, 11], 
                                            timestep=60):
        """
        Plot 1: Compare hydrogen volume fraction under ceiling for different leak positions
        
        Args:
            scenarios: List of all CFD scenarios
            save_dir: Directory to save plot
            ach: Air changes per hour (e.g., 6)
            leak_rate: Leak flow rate in g/s (e.g., 50)
            positions: List of leak positions to compare (e.g., [3, 6, 11] for corner, wall, center)
            timestep: Time index to plot (e.g., 60 for t=60s)
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True, parents=True)
        
        print(f"\n{'='*70}")
        print(f" PLOT 1: Ceiling H₂ Concentration Comparison")
        print(f" ACH={ach} h⁻¹, Leak={leak_rate} g/s, Positions={positions}, t={timestep}s")
        print(f"{'='*70}")
        
        # Find matching scenarios
        selected_scenarios = []
        position_labels = {3: 'Corner', 6: 'Wall-adjacent', 11: 'Center'}
        
        for pos in positions:
            matching = [s for s in scenarios 
                       if s['ventilation_ach'] == ach 
                       and s['leak_rate'] == leak_rate 
                       and s['position'] == pos]
            
            if matching:
                selected_scenarios.append(matching[0])
                print(f"   Found: Position {pos} ({position_labels.get(pos, 'Unknown')}) - {matching[0]['folder']}")
            else:
                print(f"    NOT FOUND: ACH={ach}, leak_rate={leak_rate}, position={pos}")
        
        if not selected_scenarios:
            print("  ERROR: No matching scenarios found!")
            return
        
        n_scenarios = len(selected_scenarios)
        fig, axes = plt.subplots(1, n_scenarios, figsize=(6*n_scenarios, 5.5))
        
        if n_scenarios == 1:
            axes = [axes]
        
        # Get ceiling level (z_max)
        z_coord = selected_scenarios[0]['grid']['z']
        z_ceiling_idx = len(z_coord) - 1
        z_ceiling_value = z_coord[z_ceiling_idx]
        
        # Find global min/max for consistent colorbar
        vmin = np.inf
        vmax = -np.inf
        for scenario in selected_scenarios:
            data = scenario['concentration_timeseries'][:, :, z_ceiling_idx, timestep]
            vmin = min(vmin, np.min(data))
            vmax = max(vmax, np.max(data))
        
        print(f"\n  Global volume fraction range: {vmin:.3f} - {vmax:.3f}")
        print(f"  Ceiling height: {z_ceiling_value:.2f} m")
        
        # Plot each scenario
        im_for_colorbar = None
        
        for i, scenario in enumerate(selected_scenarios):
            ax = axes[i]
            
            # Get coordinates
            x_coord = scenario['grid']['x']
            y_coord = scenario['grid']['y']
            
            # Extract ceiling data at timestep
            data_ceiling = scenario['concentration_timeseries'][:, :, z_ceiling_idx, timestep]
            
            # Create meshgrid
            X, Y = np.meshgrid(x_coord, y_coord, indexing='ij')
            
            # Plot
            im = ax.contourf(X, Y, data_ceiling, levels=50, cmap='jet', vmin=vmin, vmax=vmax)
            
            if im_for_colorbar is None:
                im_for_colorbar = im
            
            # Add contour lines
            contour = ax.contour(X, Y, data_ceiling, levels=10, colors='black', 
                                linewidths=0.5, alpha=0.3)
            
            # Mark leak location
            leak_x, leak_y, leak_z = scenario['leak_location']
            ax.plot(leak_x, leak_y, 'w*', markersize=10, markeredgecolor='black', 
                   markeredgewidth=1.5, label='Leak Position', zorder=10)
            
            # Mark max concentration
            max_conc = np.max(data_ceiling)
            max_idx = np.unravel_index(np.argmax(data_ceiling), data_ceiling.shape)
            max_x = x_coord[max_idx[0]]
            max_y = y_coord[max_idx[1]]
            ax.plot(max_x, max_y, 'ro', markersize=10, markeredgecolor='white', 
                   markeredgewidth=1.5, label=f'Max: {max_conc:.3f}', zorder=9)
            
            # Labels
            position_name = position_labels.get(scenario['position'], f"Position {scenario['position']}")
            ax.set_xlabel('X (m) - Length', fontsize=11)
            ax.set_ylabel('Y (m) - Width', fontsize=11)
            ax.set_title(f'{position_name}\n(Position {scenario["position"]})', 
                        fontsize=12, fontweight='bold')
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.2)
            ax.legend(loc='lower right', fontsize=9)
        
        # Add shared title and colorbar
        fig.suptitle(f'H₂ Volume Fraction Under Ceiling at t={timestep}s, ACH={ach} h⁻¹, Leak Rate={leak_rate} g/s', 
                    fontsize=14, fontweight='bold', y=0.98)
        
        # Add colorbar at bottom
        # Create axis for colorbar at the bottom
        cbar_ax = fig.add_axes([0.15, 0.08, 0.7, 0.03])  # [left, bottom, width, height]  
        # FIX: Use ScalarMappable with explicit global vmin/vmax to decouple from last im
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        norm = Normalize(vmin=vmin, vmax=vmax)
        sm = ScalarMappable(norm=norm, cmap='jet')
        cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
        cbar.set_label('H₂ Volume Fraction', fontsize=12, fontweight='bold')
        plt.tight_layout(rect=[0, 0.12, 1, 0.94])  # Leave space at top for title and colorbar         
        
        filename = f'ceiling_comparison_ach{ach}_leak{leak_rate}_pos{"-".join(map(str, positions))}_t{timestep}s.png'
        plt.savefig(save_dir / filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n    Plot saved: {save_dir / filename}")
        print(f"{'='*70}\n")
    
    
    def plot_ceiling_comparison_by_ach(self, scenarios, save_dir='output/fig',
                                        ach_values=[3, 6, 10], leak_rate=100, 
                                        position=10, timestep=60):
        """
        Plot 2: Compare hydrogen volume fraction under ceiling for different ACH values
        
        Args:
            scenarios: List of all CFD scenarios
            save_dir: Directory to save plot
            ach_values: List of ACH values to compare (e.g., [3, 6, 10])
            leak_rate: Leak flow rate in g/s (e.g., 100)
            position: Leak position number (e.g., 10)
            timestep: Time index to plot (e.g., 60 for t=60s)
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True, parents=True)
        
        print(f"\n{'='*70}")
        print(f" PLOT 2: Ceiling H₂ Concentration Comparison by ACH")
        print(f" ACH={ach_values} h⁻¹, Leak={leak_rate} g/s, Position={position}, t={timestep}s")
        print(f"{'='*70}")
        
        # Find matching scenarios
        selected_scenarios = []
        
        for ach in ach_values:
            matching = [s for s in scenarios 
                       if s['ventilation_ach'] == ach 
                       and s['leak_rate'] == leak_rate 
                       and s['position'] == position]
            
            if matching:
                selected_scenarios.append(matching[0])
                print(f"   Found: ACH={ach} h⁻¹ - {matching[0]['folder']}")
            else:
                print(f"    NOT FOUND: ACH={ach}, leak_rate={leak_rate}, position={position}")
        
        if not selected_scenarios:
            print("  ERROR: No matching scenarios found!")
            return
        
        n_scenarios = len(selected_scenarios)
        fig, axes = plt.subplots(1, n_scenarios, figsize=(6*n_scenarios, 5.5))
        
        if n_scenarios == 1:
            axes = [axes]
        
        # Get ceiling level (z_max)
        z_coord = selected_scenarios[0]['grid']['z']
        z_ceiling_idx = len(z_coord) - 1
        z_ceiling_value = z_coord[z_ceiling_idx]
        
        # Find global min/max for consistent colorbar
        vmin = np.inf
        vmax = -np.inf
        for scenario in selected_scenarios:
            data = scenario['concentration_timeseries'][:, :, z_ceiling_idx, timestep]
            vmin = min(vmin, np.min(data))
            vmax = max(vmax, np.max(data))
        
        print(f"\n  Global volume fraction range: {vmin:.3f} - {vmax:.3f}")
        print(f"  Ceiling height: {z_ceiling_value:.2f} m")
        
        # Plot each scenario
        im_for_colorbar = None
        
        for i, scenario in enumerate(selected_scenarios):
            ax = axes[i]
            
            # Get coordinates
            x_coord = scenario['grid']['x']
            y_coord = scenario['grid']['y']
            
            # Extract ceiling data at timestep
            data_ceiling = scenario['concentration_timeseries'][:, :, z_ceiling_idx, timestep]
            
            # Create meshgrid
            X, Y = np.meshgrid(x_coord, y_coord, indexing='ij')
            
            # Plot
            im = ax.contourf(X, Y, data_ceiling, levels=50, cmap='jet', vmin=vmin, vmax=vmax)
            
            if im_for_colorbar is None:
                im_for_colorbar = im
            
            # Add contour lines
            contour = ax.contour(X, Y, data_ceiling, levels=10, colors='black', 
                                linewidths=0.5, alpha=0.3)
            
            # Mark leak location
            leak_x, leak_y, leak_z = scenario['leak_location']
            ax.plot(leak_x, leak_y, 'w*', markersize=10, markeredgecolor='black', 
                   markeredgewidth=1.5, label='Leak Position', zorder=10)
            
            # Mark max concentration
            max_conc = np.max(data_ceiling)
            max_idx = np.unravel_index(np.argmax(data_ceiling), data_ceiling.shape)
            max_x = x_coord[max_idx[0]]
            max_y = y_coord[max_idx[1]]
            ax.plot(max_x, max_y, 'ro', markersize=10, markeredgecolor='white', 
                   markeredgewidth=1.5, label=f'Max: {max_conc:.3f}', zorder=9)
            
            # Labels
            ax.set_xlabel('X (m) - Length', fontsize=11)
            ax.set_ylabel('Y (m) - Width', fontsize=11)
            ax.set_title(f'ACH = {scenario["ventilation_ach"]} h⁻¹', 
                        fontsize=12, fontweight='bold')
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.2)
            ax.legend(loc='upper right', fontsize=9)
        
        # Add shared title and colorbar
        fig.suptitle(f'H₂ olume FractionUnder Ceiling at t={timestep}s, Leak Rate={leak_rate} g/s, Position {position}', 
                    fontsize=14, fontweight='bold', y=0.98)
        
        # Add colorbar at bottom
        # Create axis for colorbar at the top
        cbar_ax = fig.add_axes([0.15, 0.08, 0.7, 0.03])  # [left, bottom, width, height]  
        # FIX: Use ScalarMappable with explicit global vmin/vmax to decouple from last im
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        norm = Normalize(vmin=vmin, vmax=vmax)
        sm = ScalarMappable(norm=norm, cmap='jet')
        cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
        cbar.set_label('H₂ Volume Fraction', fontsize=12, fontweight='bold')
        plt.tight_layout(rect=[0, 0.12, 1, 0.94])  # Leave space at top for title and colorbar         

        filename = f'ceiling_comparison_ach{"-".join(map(str, ach_values))}_leak{leak_rate}_pos{position}_t{timestep}s.png'
        plt.savefig(save_dir / filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n   Plot saved: {save_dir / filename}")
        print(f"{'='*70}\n")
    
    
    def plot_ceiling_comparison_by_leak_rate(self, scenarios, save_dir='output/fig',
                                              ach=6, leak_rates=[1, 30, 50, 100, 150], 
                                              position=10, timestep=60):
        """
        Plot 3: Compare hydrogen volume fraction under ceiling for different leak rates
        
        Args:
            scenarios: List of all CFD scenarios
            save_dir: Directory to save plot
            ach: Air changes per hour (e.g., 6)
            leak_rates: List of leak rates in g/s (e.g., [1, 30, 50, 100, 150])
            position: Leak position number (e.g., 10)
            timestep: Time index to plot (e.g., 60 for t=60s)
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True, parents=True)
        
        print(f"\n{'='*70}")
        print(f" PLOT 3: Ceiling H₂ Concentration Comparison by Leak Rate")
        print(f" ACH={ach} h⁻¹, Leak Rates={leak_rates} g/s, Position={position}, t={timestep}s")
        print(f"{'='*70}")
        
        # Find matching scenarios
        selected_scenarios = []
        
        for rate in leak_rates:
            matching = [s for s in scenarios 
                       if s['ventilation_ach'] == ach 
                       and s['leak_rate'] == rate 
                       and s['position'] == position]
            
            if matching:
                selected_scenarios.append(matching[0])
                print(f"   Found: Leak Rate={rate} g/s - {matching[0]['folder']}")
            else:
                print(f"    NOT FOUND: ACH={ach}, leak_rate={rate}, position={position}")
        
        if not selected_scenarios:
            print("  ERROR: No matching scenarios found!")
            return
        
        n_scenarios = len(selected_scenarios)
        
        # Determine layout based on number of scenarios
        if n_scenarios <= 3:
            n_rows, n_cols = 1, n_scenarios
            figsize = (6*n_cols, 5)
        else:
            n_rows = 2
            n_cols = (n_scenarios + 1) // 2
            figsize = (6*n_cols, 10)
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        
        if n_scenarios == 1:
            axes = [axes]
        else:
            axes = axes.flatten() if n_scenarios > 3 else axes
        
        # Get ceiling level (z_max)
        z_coord = selected_scenarios[0]['grid']['z']
        z_ceiling_idx = len(z_coord) - 1
        z_ceiling_value = z_coord[z_ceiling_idx]
        
        # Find global min/max for consistent colorbar
        vmin = np.inf
        vmax = -np.inf
        for scenario in selected_scenarios:
            data = scenario['concentration_timeseries'][:, :, z_ceiling_idx, timestep]
            vmin = min(vmin, np.min(data))
            vmax = max(vmax, np.max(data))
        
        print(f"\n  Global volume fraction range: {vmin:.3f} - {vmax:.3f}")
        print(f"  Ceiling height: {z_ceiling_value:.2f} m")
        
        # Plot each scenario
        im_for_colorbar = None
        
        for i, scenario in enumerate(selected_scenarios):
            ax = axes[i]
            
            # Get coordinates
            x_coord = scenario['grid']['x']
            y_coord = scenario['grid']['y']
            
            # Extract ceiling data at timestep
            data_ceiling = scenario['concentration_timeseries'][:, :, z_ceiling_idx, timestep]
            
            # Create meshgrid
            X, Y = np.meshgrid(x_coord, y_coord, indexing='ij')
            
            # Plot
            im = ax.contourf(X, Y, data_ceiling, levels=50, cmap='jet', vmin=vmin, vmax=vmax)
            
            if im_for_colorbar is None:
                im_for_colorbar = im
            
            # Add contour lines
            contour = ax.contour(X, Y, data_ceiling, levels=10, colors='black', 
                                linewidths=0.5, alpha=0.3)
            
            # Mark leak location
            leak_x, leak_y, leak_z = scenario['leak_location']
            ax.plot(leak_x, leak_y, 'w*', markersize=10, markeredgecolor='black', 
                   markeredgewidth=1.5, label='Leak Position', zorder=10)
            
            # Mark max concentration
            max_conc = np.max(data_ceiling)
            max_idx = np.unravel_index(np.argmax(data_ceiling), data_ceiling.shape)
            max_x = x_coord[max_idx[0]]
            max_y = y_coord[max_idx[1]]
            ax.plot(max_x, max_y, 'ro', markersize=10, markeredgecolor='white', 
                   markeredgewidth=1.5, label=f'Max: {max_conc:.3f}', zorder=9)
            
            # Labels
            ax.set_xlabel('X (m) - Length', fontsize=11)
            ax.set_ylabel('Y (m) - Width', fontsize=11)
            ax.set_title(f'Leak Rate = {scenario["leak_rate"]} g/s', 
                        fontsize=12, fontweight='bold')
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.2)
            ax.legend(loc='upper right', fontsize=9)
        
        # Hide unused subplots if any
        if n_scenarios < len(axes):
            for i in range(n_scenarios, len(axes)):
                axes[i].axis('off')
        
        # Add shared title and colorbar
        fig.suptitle(f'H₂ Concentration Under Ceiling at t={timestep}s\n'
                    f'ACH={ach} h⁻¹, Position {position}', 
                    fontsize=14, fontweight='bold', y=0.96)
        
        # Add colorbar at bottom
        if n_rows == 1:
            cbar_ax = fig.add_axes([0.15, 0.08, 0.7, 0.03]) # [left, bottom, width, height]  
            plt.tight_layout(rect=[0, 0.12, 1, 0.94])
        else:
            cbar_ax = fig.add_axes([0.15, 0.04, 0.7, 0.02])
            plt.tight_layout(rect=[0, 0.08, 1, 0.94])
        
        # FIX: Use ScalarMappable with explicit global vmin/vmax to decouple from last im
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        norm = Normalize(vmin=vmin, vmax=vmax)
        sm = ScalarMappable(norm=norm, cmap='jet')
        cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
        cbar.set_label('H₂ Volume Fraction', fontsize=12, fontweight='bold')
        
        filename = f'ceiling_comparison_ach{ach}_leak{"-".join(map(str, leak_rates))}_pos{position}_t{timestep}s.png'
        plt.savefig(save_dir / filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n   Plot saved: {save_dir / filename}")
        print(f"{'='*70}\n")

# ============================================================================
# PART 3: FACILITY CONFIGURATION
# ============================================================================

class ParkingGarageFacility:
    """Define facility from CFD grid"""
    
    def __init__(self, x_grid: np.ndarray, y_grid: np.ndarray, z_grid: np.ndarray):
        """Initialize facility from CFD grid"""
        self.length = x_grid.max() - x_grid.min()
        self.width = y_grid.max() - y_grid.min()
        self.height = z_grid.max() - z_grid.min()
        
        self.x_min, self.x_max = x_grid.min(), x_grid.max()
        self.y_min, self.y_max = y_grid.min(), y_grid.max()
        self.z_min, self.z_max = z_grid.min(), z_grid.max()
        
        # Sensor constraints
        self.n_sensors = 15
        self.sensor_height_range = (self.z_max - 0.1, self.z_max + 0.1)  # Ceiling-mounted
        self.min_sensor_spacing = 5.0
        
        # Leak detection thresholds
        self.lfl_threshold = 0.04  # 4% vol
        self.detection_threshold = 0.001  # 0.1% vol
        
        # Columns
        self.columns = self._generate_column_positions()
    
    def _generate_column_positions(self) -> List[Tuple[float, float]]:
        """Generate column positions"""
        columns = []
        spacing = 6.0
        x = self.x_min + spacing
        while x < self.x_max:
            y = self.y_min + spacing
            while y < self.y_max:
                columns.append((x, y))
                y += spacing
            x += spacing
        return columns
    
    def is_feasible_sensor_location(self, x: float, y: float, z: float) -> bool:
        """Check if sensor location is feasible"""
        if not (self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max):
            return False
        if not (self.sensor_height_range[0] <= z <= self.sensor_height_range[1]):
            return False
        
        for col_x, col_y in self.columns:
            if np.sqrt((x - col_x)**2 + (y - col_y)**2) < 0.5:
                return False
        
        return True
    
    def print_info(self):
        """Print facility information"""
        print(f"\nFacility Configuration (from CFD grid):")
        print(f"  Dimensions: {self.length:.1f}m × {self.width:.1f}m × {self.height:.1f}m")
        print(f"  X range: {self.x_min:.1f} to {self.x_max:.1f} m")
        print(f"  Y range: {self.y_min:.1f} to {self.y_max:.1f} m")
        print(f"  Z range: {self.z_min:.1f} to {self.z_max:.1f} m")
        print(f"  Sensor height: {self.sensor_height_range[0]:.1f} - {self.sensor_height_range[1]:.1f} m")
        print(f"  Columns: {len(self.columns)}")


    
# ============================================================================
# PART 4: CFDDataGenerator
# ============================================================================

def CFDDataGenerator():
    """Main execution pipeline"""
    
    print(f"\n{'='*70}")
    print(" INTEGRATED CFD NetCDF TO SENSOR OPTIMIZATION PIPELINE")
    print(f"{'='*70}\n")
    
    # ====================================================================
    # STEP 1: Process all CFD scenarios
    # ====================================================================
    print("[STEP 1] Processing CFD scenarios from NetCDF files...")
    
    builder = CFDScenarioBuilder(cfd_data_dir='cfd_data')
    scenarios = builder.process_all_scenarios()
    
    if len(scenarios) == 0:
        print("\n  No scenarios loaded!")
        return


    # Plot 1: Compare different leak positions at fixed ACH and leak rate
    builder.plot_ceiling_comparison_by_position(
        scenarios,
        save_dir='output/fig',
        ach=6,              # ACH = 6 h⁻¹
        leak_rate=50,       # 50 g/s
        positions=[3, 6, 11],  # Corner, wall-adjacent, center
        timestep=60         # t = 60s
    )
    
    # Plot 2: Compare different ACH values at fixed leak rate and position
    builder.plot_ceiling_comparison_by_ach(
        scenarios,
        save_dir='output/fig',
        ach_values=[3, 6, 10],  # Compare 3, 6, 10 h⁻¹
        leak_rate=100,          # 100 g/s
        position=10,            # Position 10
        timestep=60             # t = 60s
    )
    
    # Plot 3: Compare different leak rates at fixed ACH and position
    builder.plot_ceiling_comparison_by_leak_rate(
        scenarios,
        save_dir='output/fig',
        ach=6,                      # ACH = 6 h⁻¹
        leak_rates=[1, 30, 50, 100, 150],  # Different leak rates
        position=10,                # Position 10
        timestep=60                 # t = 60s
    )

    
    # =====================================================================
    # Data Split:70/15/15 Split (Train/GA, Val, Test)
    # =====================================================================
    # Create coarse labels for stratification (e.g., combine leak_rate + ventilation_ach as string)
    # This ensures classes have multiple samples (5 rates x 3 ACH = 15 classes, each with ~12 samples if balanced)
    labels = [f"{s['leak_rate']}_{s['ventilation_ach']}" for s in scenarios]
        
    # First split: train (70%) vs. temp (30%)
    train_scens, temp_scens, train_labels, temp_labels = train_test_split(
        scenarios, labels, test_size=0.3, stratify=labels, random_state=42
    )
        
    # Then split temp into val (15%) and test (15%)
    val_scens, test_scens, val_labels, test_labels = train_test_split(
        temp_scens, temp_labels, test_size=0.5,
        stratify=temp_labels, random_state=42
    )
    # Expected sizes: train ~126, val ~27, test ~27
    print("\n  Data Split:70/15/15 Split (Train/GA, Val, Test) succesfully")
    
    # ====================================================================
    # STEP 2: Save metadata and HDF5
    # ====================================================================
    print("\n[STEP 2] Saving scenario data...")
    
    metadata_df = builder.save_metadata_csv()
    print(f"\nMetadata summary:")
    print(metadata_df.to_string())
    
    builder.save_to_hdf5()
    
    # ====================================================================
    # STEP 3: Create facility from CFD grid
    # ====================================================================
    print("\n[STEP 3] Creating facility configuration...")
    
    x_grid = scenarios[0]['grid']['x']
    y_grid = scenarios[0]['grid']['y']
    z_grid = scenarios[0]['grid']['z']
    
    facility = ParkingGarageFacility(x_grid, y_grid, z_grid)
    facility.print_info()
    
    # ====================================================================
    # STEP 4: Summary statistics
    # ====================================================================
    print(f"\n[STEP 4] Summary Statistics")
    print(f"{'='*70}")
    print(f"\nTotal scenarios loaded: {len(scenarios)}")
    print(f"\nScenario parameters:")
    
    # Unique parameters
    unique_ach = sorted(set(s['ventilation_ach'] for s in scenarios))
    unique_rates = sorted(set(s['leak_rate'] for s in scenarios))
    unique_positions = sorted(set(s['position'] for s in scenarios))
    
    print(f"  Ventilation ACH values: {unique_ach}")
    print(f"  Leak rates (g/s): {unique_rates}")
    print(f"  Leak positions: {unique_positions}")
    print(f"\nConcentration ranges (across all scenarios):")
    # Use timeseries last timestep if concentration_field not available
    if 'concentration_field' in scenarios[0]:
        all_max_conc = max(s['concentration_field'].max() for s in scenarios)
        all_min_conc = min(s['concentration_field'].min() for s in scenarios)
    else:
        # Extract from timeseries
        all_max_conc = max(s['concentration_timeseries'][:, :, :, -1].max() for s in scenarios)
        all_min_conc = min(s['concentration_timeseries'][:, :, :, -1].min() for s in scenarios)
    print(f"  Min: {all_min_conc:.0f} ")
    print(f"  Max: {all_max_conc:.0f} ")
    
    # ====================================================================
    # STEP 5: Display scenario information
    # ====================================================================
    print(f"\n{'='*70}")
    print(" SCENARIOS READY FOR GA OPTIMIZATION")
    print(f"{'='*70}\n")
    print("Scenario dictionaries contain:")
    print("  - 'concentration_timeseries': 4D time-series (shape: nx, ny, nz, timesteps)")
    print("  - 'concentration_field': 3D steady-state (derived from last timestep, optional)")
    print("  - 'grid': x, y, z coordinate arrays")
    print("  - 'leak_location': (x, y, z) position in meters")
    print("  - 'leak_rate': leak rate in g/s")
    print("  - 'ventilation_ach': ventilation in Air Changes per Hour")
    
    print(f"\n -- ALL SCENARIOS PROCESSED SUCCESSFULLY!")
    print(f"\nGenerated files:")
    print(f"  - output/data/cfd_scenario_metadata.csv")
    print(f"  - output/data/cfd_scenarios.h5")
    
    return scenarios, train_scens, val_scens, test_scens, facility


def compute_detection_radius_from_cfd(
    scenarios: List[Dict],
    detection_threshold: float = 0.001,
    reference_time_s: float = 10.0,
    z_strategy: str = "ceiling",
    exceedance_distance_percentile: float = 50.0,
    scenario_aggregation_percentile: float = 50.0,
    save_path: str = "output/data/calibrated_detection_radius.json",
) -> float:
    """
    Estimate one constant geometric detection radius from CFD exceedance maps.

    Method:
    - For each scenario, at a chosen time and z-slice, find all (x, y) points where
      concentration >= detection_threshold.
    - Compute distances from the leak location to those exceeded points.
    - Use ``exceedance_distance_percentile`` as that scenario's effective radius.
    - Aggregate scenario radii using ``scenario_aggregation_percentile`` to get a
      single constant radius.

    Notes:
    - This returns a scenario-calibrated surrogate radius for geometric coverage.
    - The computed value is also saved to ``save_path``.
    """
    if len(scenarios) == 0:
        raise ValueError("scenarios is empty")

    per_scenario_radii = []
    skipped = 0

    for scenario in scenarios:
        conc = scenario.get("concentration_timeseries", None)
        grid = scenario.get("grid", None)
        leak = scenario.get("leak_location", None)
        if conc is None or grid is None or leak is None or conc.ndim != 4:
            skipped += 1
            continue

        x = np.asarray(grid["x"])
        y = np.asarray(grid["y"])
        z = np.asarray(grid["z"])
        n_t = conc.shape[3]
        t_idx = int(np.clip(round(reference_time_s), 0, n_t - 1))

        if z_strategy == "ceiling":
            z_idx = len(z) - 1
        elif z_strategy == "floor":
            z_idx = 0
        elif z_strategy == "leak_height":
            z_idx = int(np.argmin(np.abs(z - leak[2])))
        else:
            raise ValueError("z_strategy must be one of: 'ceiling', 'floor', 'leak_height'")

        field_xy = conc[:, :, z_idx, t_idx]
        exceed_mask = field_xy >= detection_threshold
        if not np.any(exceed_mask):
            skipped += 1
            continue

        X, Y = np.meshgrid(x, y, indexing="ij")
        distances = np.sqrt((X[exceed_mask] - leak[0])**2 + (Y[exceed_mask] - leak[1])**2)
        if distances.size == 0:
            skipped += 1
            continue

        r_eff = float(np.percentile(distances, exceedance_distance_percentile))
        per_scenario_radii.append(r_eff)

    if len(per_scenario_radii) == 0:
        raise RuntimeError(
            "No valid exceedance points found. Check threshold/time/z_strategy against scenarios."
        )

    radius_const = float(np.percentile(per_scenario_radii, scenario_aggregation_percentile))

    with open(save_path, "w") as f:
        json.dump(
            {
                "detection_radius": radius_const,
                "n_used_scenarios": len(per_scenario_radii),
                "n_skipped_scenarios": skipped,
            },
            f,
            indent=2,
        )

    return radius_const

# ============================================================================
# PART 5: SENSOR READING EXTRACTION
# ============================================================================

class SensorDataExtractor:
    """Extract sensor readings from CFD concentration fields"""
    
    def __init__(self, scenarios: List[Dict]):
        self.scenarios = scenarios
        self._save_extractor_info()
    
    def _save_extractor_info(self):
        """Save extractor configuration to JSON"""
        info = {
            'n_scenarios': len(self.scenarios),
            'scenario_ids': [s['id'] for s in self.scenarios[:10]],  # First 10
            'note': 'Full scenario data stored in cfd_scenarios.h5'
        }
        
        with open('output/data/extractor_info.json', 'w') as f:
            json.dump(info, f, indent=2)
    
    def extract_readings(self, sensor_config: List[Tuple[float, float, float]], 
                        scenario: Dict) -> np.ndarray:
        """
        Extract concentration readings at sensor locations
        
        Args:
            sensor_config: List of (x, y, z) sensor positions
            scenario: CFD scenario dictionary
            
        Returns:
            Array of concentration values at sensor locations
        """
        x_grid = scenario['grid']['x']
        y_grid = scenario['grid']['y']
        z_grid = scenario['grid']['z']
        # Get concentration field - use last timestep of timeseries if concentration_field not available
        if 'concentration_field' in scenario:
            C_field = scenario['concentration_field']
        else:
            # Extract from timeseries (last timestep as steady-state)
            C_timeseries = scenario['concentration_timeseries']
            if C_timeseries.ndim == 4:  # (nx, ny, nz, timesteps)
                C_field = C_timeseries[:, :, :, -1]
            else:  # (timesteps, n_grid) - already flattened
                # Need to reshape back to 3D - this shouldn't happen for CFD data
                C_field = C_timeseries[-1, :]
        
        # Create interpolator
        interpolator = RegularGridInterpolator(
            (x_grid, y_grid, z_grid), 
            C_field,
            method='linear',
            bounds_error=False,
            fill_value=0.0
        )
        
        # Extract concentrations at sensor positions
        readings = interpolator(sensor_config)
        
        return readings
    
    def extract_timeseries(self, sensor_config: List[Tuple[float, float, float]], 
                          scenario: Dict) -> np.ndarray:
        """
        Extract time series at sensor locations
        
        Returns:
            Array of shape (n_sensors, n_timesteps) with concentration time series
        """
        C_timeseries = scenario['concentration_timeseries']
        n_timesteps = C_timeseries.shape[-1]
        n_sensors = len(sensor_config)
        
        readings_timeseries = np.zeros((n_sensors, n_timesteps))
        
        for t in range(n_timesteps):
            scenario_t = scenario.copy()
            scenario_t['concentration_field'] = C_timeseries[:, :, :, t]
            readings_timeseries[:, t] = self.extract_readings(sensor_config, scenario_t)
        
        return readings_timeseries
    
    def save_sample_timeseries_data(self, sensor_config: List[Tuple], n_samples: int = 5):
        """
        Save sample time series data to CSV for inspection
        
        This demonstrates what the ML model will use in Phase 3
        """
        print(f"\nSaving sample time series data for {n_samples} scenarios...")
        
        for i, scenario in enumerate(self.scenarios[:n_samples]):
            timeseries = self.extract_timeseries(sensor_config, scenario)
            
            # Create DataFrame with time as index and sensors as columns
            # time_array = np.linspace(0, self.scenario['concentration_timeseries'].shape[-1], timeseries.shape[1])
            time_array = np.linspace(0, timeseries.shape[1], timeseries.shape[1])            
            
            df = pd.DataFrame(
                timeseries.T, 
                columns=[f'Sensor_{j+1}' for j in range(len(sensor_config))],
                index=time_array
            )
            df.index.name = 'Time_s'
            
            csv_path = f'output/data/timeseries_scenario_{scenario["id"]}.csv'
            df.to_csv(csv_path)
            
            if i == 0:
                print(f"  Example: {csv_path}")
        
        print(f" -- Saved {n_samples} time series files to output/data/")

# ============================================================================
# PART 6: GENETIC ALGORITHM FOR SENSOR OPTIMIZATION
# ============================================================================

class SensorOptimizationGA:
    """Optimize sensor placement using Genetic Algorithm"""
    
    def __init__(self, facility: ParkingGarageFacility, 
                 scenarios: List[Dict],
                 extractor: SensorDataExtractor,
                 detection_radius: Optional[float] = None):
        self.facility = facility
        self.scenarios = scenarios
        self.extractor = extractor
        # Keep geometric radius local to this optimizer instance to avoid
        # module-global mismatches when imported from different contexts.
        self.detection_radius = (
            detection_radius if detection_radius is not None
            else GEOMETRIC_DETECTION_RADIUS
        )
        
        # GA parameters
        self.population_size = 150
        self.n_generations = 100   
        self.crossover_prob = 0.7
        self.mutation_prob = 0.15
        self.tournament_size = 3
        
        # Setup DEAP framework
        self._setup_deap()
    
    def _setup_deap(self):
        """Initialize DEAP genetic algorithm framework"""
        # Create fitness and individual classes
        if not hasattr(creator, "FitnessMax"):
            creator.create("FitnessMax", base.Fitness, weights=(1.0,))  # Maximize fitness
        if not hasattr(creator, "Individual"):
            creator.create("Individual", list, fitness=creator.FitnessMax)
        
        self.toolbox = base.Toolbox()
        
        # Gene: (x, y, z) sensor position
        self.toolbox.register("attr_x", random.uniform, 0, self.facility.length)
        self.toolbox.register("attr_y", random.uniform, 0, self.facility.width)
        self.toolbox.register("attr_z", random.uniform, *self.facility.sensor_height_range)
        
        # Individual: List of n_sensors positions
        self.toolbox.register("individual", self._create_individual)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        
        # Genetic operators
        self.toolbox.register("evaluate", self.evaluate_fitness)
        self.toolbox.register("mate", self.crossover)
        self.toolbox.register("mutate", self.mutate)
        self.toolbox.register("select", tools.selTournament, tournsize=self.tournament_size)
    
    def _create_individual(self):
        """Create a random valid sensor configuration"""
        sensors = []
        max_attempts = 1000
        
        # # Force placement of a sensor at the center of the critical area.
        # critical_zone = (25, 15)  # Optional center of the critical area
        # sensors.append((critical_zone[0], critical_zone[1], self.facility.sensor_height_range[1]))
        # for _ in range(self.facility.n_sensors - 1):
        for _ in range(self.facility.n_sensors):            
            
            attempts = 0
            while attempts < max_attempts:
                x = self.toolbox.attr_x()
                y = self.toolbox.attr_y()
                z = self.toolbox.attr_z()
                
                # Check feasibility and spacing
                if self.facility.is_feasible_sensor_location(x, y, z):
                    if self._check_spacing(sensors, (x, y, z)):
                        sensors.append((x, y, z))
                        break
                attempts += 1
            
            if attempts >= max_attempts:
                # Fallback: Place randomly without strict constraints
                sensors.append((
                    random.uniform(5, self.facility.length - 5),
                    random.uniform(5, self.facility.width - 5),
                    self.facility.sensor_height_range[1]
                ))
        
        return creator.Individual(sensors)
    
    def _check_spacing(self, existing_sensors: List, new_sensor: Tuple) -> bool:
        """Check minimum spacing constraint and lightly repair if violated"""
        if not existing_sensors:
            return True
        
        for sensor in existing_sensors:
            # dist = np.sqrt(sum((a - b)**2 for a, b in zip(sensor, new_sensor)))
            dx = new_sensor[0] - sensor[0]
            dy = new_sensor[1] - sensor[1]
            dist = np.sqrt(dx**2 + dy**2)
            if dist < self.facility.min_sensor_spacing:
                # return False
                
                # Slightly shift new_sensor to ensure the minimum spacing is maintained.
                scale = self.facility.min_sensor_spacing / (dist + 1e-6)
                new_sensor = (
                    sensor[0] + dx * scale,
                    sensor[1] + dy * scale,
                    new_sensor[2]
                )
        return True
    
    def evaluate_fitness(self, individual: List[Tuple]) -> Tuple[float]:
        """
        Evaluate fitness of sensor configuration
        
        Fitness = α·SignalDiversity + β·DetectionProb + γ·Coverage + δ·SpeedScore - Penalties
        All components normalized to [0, 1] range for meaningful combination 

        Returns:
            Tuple[float]: Combined fitness score
       
        Note: If your goal is detection performance only, set alpha = 0 and reweight others. 
        Keep diversity only if you also optimize source localization/diagnostics (observability), 
        and then keep it small (alpha ~ 0.02-0.05) as a tie-breaker.
            
            
        """
        sensor_config = individual
        
        # Initialize metrics
        total_detection_prob = 0
        total_signal_diversity = 0
        total_scenarios = len(self.scenarios)
   
        #######################################################################
        # method: using trasiant concentration (over time) note: very time consuming
        #######################################################################
        # NEW: 1. search the max all over the time-series data
        #      2. add the timing component (transient data)
        detection_times = []
        scores = []  #  speedscore list of each scenario
        # Get max timesteps (handle only CFD data)
        max_timesteps = self.scenarios[0]['concentration_timeseries'].shape[3]  
        
        for scenario in self.scenarios: # Evaluate on all CFD scenarios
            # Extract readings over time (shape: n_sensors x timesteps)
            timeseries_readings = self.extractor.extract_timeseries(sensor_config, scenario)

            # Detection: max over time and sensors > threshold
            if np.max(timeseries_readings) > self.facility.detection_threshold:
                total_detection_prob += 1
           
            # Signal Diversity: variance over sensors and time (more realistic for transient leaks)
            if np.std(timeseries_readings) > 0:
                normalized_var = np.var(timeseries_readings) / (np.mean(timeseries_readings) + 1e-6)
                total_signal_diversity += np.tanh(normalized_var)   # [0,1]
        
            # Find first detection
            detected = False
            for t in range(timeseries_readings.shape[1]):
                if np.max(timeseries_readings[:, t]) > self.facility.detection_threshold:
                    detection_times.append(t)
                    detected = True
                    break
            
            if not detected:
                detection_times.append(max_timesteps)  # Penalty for non-detection        

        detection_rate = total_detection_prob / total_scenarios
        avg_signal_diversity = total_signal_diversity / total_scenarios               

        # Compute speedscore
        # Normalize: 0 timesteps → score=1.0, max_timesteps → score=0.0
        for t in detection_times:
            if t is None or t >= max_timesteps:
                # Non-detection: hard penalty, clearly below any detection score
                scores.append(0.0)
            else:
                # Detection: smooth decay from 1.0 → 0.0 over [0, max_timesteps]
                # scores.append(1.0 - t / max_timesteps)  # linear
                scores.append(np.exp(-3 * t / max_timesteps))    # exponential, punishes late detection harder
        SpeedScore = np.mean(scores)

        # Weights for the four metrics
        alpha, beta, gamma, delta = 0.0, 0.35, 0.30, 0.35

        # Coverage: Check if critical zones are covered
        coverage_score = self._evaluate_coverage(sensor_config)
        
        # Constraint penalties (normalized to [0, 1])
        penalty = self._calculate_penalties(sensor_config)

        fitness = (alpha * avg_signal_diversity + 
                   beta * detection_rate + 
                   gamma * coverage_score +
                   delta * SpeedScore -
                   penalty)
        
        return (fitness,)

    def _evaluate_coverage(self, sensor_config: List[Tuple]) -> float:
        """Evaluate spatial coverage of sensor network"""
        critical_zones = [
            (10, 10, 8, 8),   # (x_center, y_center, width, height)
            (25, 15, 10, 10),
            (40, 20, 8, 8),
        ]
        
        coverage_radius = self.detection_radius
        total_coverage_score = 0
        
        for zone_x, zone_y, zone_w, zone_h in critical_zones:
            # Sample multiple points within the zone
            sample_points = []
            for dx in np.linspace(-zone_w/2, zone_w/2, 5):  # Sample across width, 5 points is somewhat arbitrary
                for dy in np.linspace(-zone_h/2, zone_h/2, 5):  # Sample across height, 5 points is somewhat arbitrary
                    sample_points.append((zone_x + dx, zone_y + dy))
            
            zone_coverage = 0
            for px, py in sample_points:
                sensors_covering = 0
                for sx, sy, sz in sensor_config:
                    dist = np.sqrt((sx - px)**2 + (sy - py)**2)
                    if dist <= coverage_radius:
                        sensors_covering += 1

                # Reward 2-3 sensors, penalize <2 or >3
                if 2 <= sensors_covering <= 3:
                    zone_coverage += 1  # Full point
                elif sensors_covering < 2:
                    zone_coverage += 0  # No point
                else:  # >3: slight penalty, but still covered
                    zone_coverage += 0.8  # Partial credit to avoid over-penalizing redundancy 
            
            total_coverage_score += zone_coverage / len(sample_points)
        
        return total_coverage_score / len(critical_zones)  # Average coverage across all zones    
    

    def _calculate_penalties(self, sensor_config: List[Tuple]) -> float:
        """
        Calculate constraint violation penalties, NORMALIZED to [0, 1] range
        
        Returns:
            penalty: Normalized penalty score in [0, 1]
                     0 = no violations (perfect)
                     1 = maximum violations (worst case)
        """
        # Track individual penalty components
        spacing_penalty = 0.0
        feasibility_penalty = 0.0
        coverage_penalty = 0.0        
        # 1. SPACING VIOLATIONS - Normalize by maximum possible violations
        n_sensors = len(sensor_config)
        max_spacing_violations = n_sensors * (n_sensors - 1) / 2  # All pairs violate
        
        spacing_violations = 0
        for i, s1 in enumerate(sensor_config):
            for s2 in sensor_config[i+1:]:
                dist = np.sqrt(sum((a - b)**2 for a, b in zip(s1, s2)))
                if dist < self.facility.min_sensor_spacing:
                    # Violation severity: 0 (at threshold) to 1 (same location)
                    violation_severity = (self.facility.min_sensor_spacing - dist) / self.facility.min_sensor_spacing
                    spacing_violations += violation_severity
        
        # Normalize to [0, 1]
        spacing_penalty = spacing_violations / max_spacing_violations if max_spacing_violations > 0 else 0
        
        # 2. FEASIBILITY VIOLATIONS - Normalize by number of sensors
        feasibility_violations = sum(
            1 for x, y, z in sensor_config 
            if not self.facility.is_feasible_sensor_location(x, y, z)
        )
        feasibility_penalty = feasibility_violations / n_sensors  # [0, 1]
        

        # 3. COVERAGE VIOLATIONS - Already normalized
        blind_area_ratio, single_coverage, double_coverage, triple_coverage = self._calculate_coverage_statistics(sensor_config)  # [0, 1]
        coverage_penalty = blind_area_ratio
        
        if double_coverage < 0.8:
            coverage_penalty += (0.8 - double_coverage) * 0.5

        # 4. WALL PROXIMITY VIOLATIONS
        wall_margin = 1.0  # Minimum distance (meters) between sensor and wall, adjustable as needed.
        
        wall_violations = 0.0
        for x, y, z in sensor_config:
            # Minimum distance to any of the four walls
            min_dist_to_wall = min(
                x,                          # west wall 
                self.facility.length - x,   # east wall
                y,                          # south wall
                self.facility.width - y     # north wall
            )
            if min_dist_to_wall < wall_margin:
                # Severity: 0 at margin boundary → 1 at the wall face
                severity = (wall_margin - min_dist_to_wall) / wall_margin
                wall_violations += severity
        
        # Normalize to [0, 1]
        wall_penalty = wall_violations / n_sensors

        # Combine penalties with weights (should sum to 1.0)
        w_spacing = 0.2
        w_feasibility = 0.2
        w_coverage = 0.3
        w_wall = 0.3
        
        total_penalty = (w_spacing * spacing_penalty + 
                         w_feasibility * feasibility_penalty + 
                         w_coverage * coverage_penalty +
                         w_wall * wall_penalty)
        
        return total_penalty  # Guaranteed [0, 1]
    
    def _calculate_coverage_statistics(self, sensor_config: List[Tuple]) -> float:
        """
        Calculate the ratio of facility area that is NOT covered by any sensor
        
        Coverage definition: A point is "covered" if within detection radius 
        of at least one sensor.
        
        Args:
            sensor_config: List of (x, y, z) sensor positions
            
        Returns:
            blind_area_ratio: Fraction of floor area not covered (0 to 1)
                             0 = full coverage, 1 = no coverage
            single_coverage : Fraction of floor area covered by 1 sencor
            double_coverage : Fraction of floor area covered by >2 sencors
            triple_coverage : Fraction of floor area covered by >3 sencors                
                             
        """
        # Define detection radius (same as used in fitness evaluation)
        detection_radius = self.detection_radius

        # Create fine grid for coverage calculation
        x_grid = np.linspace(0, self.facility.length, 100)
        y_grid = np.linspace(0, self.facility.width, 60)
        X, Y = np.meshgrid(x_grid, y_grid)
        
        # Calculate coverage at each grid point
        coverage = np.zeros_like(X)
        
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                x_point = X[i, j]
                y_point = Y[i, j]
                
                # Count how many sensors cover this point
                sensors_covering = 0
                for sx, sy, sz in sensor_config:
                    dist = np.sqrt((x_point - sx)**2 + (y_point - sy)**2)
                    if dist <= detection_radius:
                        sensors_covering += 1
                
                coverage[i, j] = sensors_covering
        
        # Calculate statistics
        covered_points = np.sum(coverage > 0)
        total_points = coverage.size
        coverage_ratio = covered_points / total_points
        blind_area_ratio = 1.0 - coverage_ratio
        
        # Multiple coverage statistics
        single_coverage = np.sum(coverage == 1) / total_points
        double_coverage = np.sum(coverage >= 2) / total_points
        triple_coverage = np.sum(coverage >= 3) / total_points
        
        return blind_area_ratio, single_coverage, double_coverage, triple_coverage
    
    def crossover(self, ind1, ind2):
        """Uniform crossover: swap random sensors between parents"""
        for i in range(len(ind1)):
            if random.random() < 0.5:
                ind1[i], ind2[i] = ind2[i], ind1[i]
        return ind1, ind2
    
    def mutate(self, individual):
        """Gaussian mutation: perturb sensor positions"""
        for i in range(len(individual)):
            if random.random() < self.mutation_prob:
                x, y, z = individual[i]
                scale = 2.0  # std dev
                if individual.fitness.valid and individual.fitness.values[0] > 0.8:
                    scale = 1.0  # if high fitness, then small std dev
                # Add Gaussian noise
                x += random.gauss(0, scale)  # ±2m or ±1m std dev
                y += random.gauss(0, scale)
                z += random.gauss(0, 0.1)  # ±0.1m in height
                
                # Clip to bounds
                x = np.clip(x, 0, self.facility.length)
                y = np.clip(y, 0, self.facility.width)
                z = np.clip(z, *self.facility.sensor_height_range)
                
                individual[i] = (x, y, z)
        
        return (individual,)
    
    def run_optimization(self) -> Tuple[List, Dict]:
        """Run genetic algorithm optimization.
        
        """
        print("\n" + "="*70)
        print("STARTING GENETIC ALGORITHM OPTIMIZATION")
        print("="*70)
        print(f"Population size: {self.population_size}")
        print(f"Generations: {self.n_generations}")
        print(f"Number of scenarios: {len(self.scenarios)}")
        print(f"Number of sensors: {self.facility.n_sensors}")
        
        # Create initial population
        population = self.toolbox.population(n=self.population_size)

        # ── Comparison-logger instrumentation ────────────────────────────────
        _t_opt_start     = _time.time()
        _n_true_evals    = 0
        _convergence_trace = []
        # ─────────────────────────────────────────────────────────────────────

        # Statistics tracking
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("avg", np.mean)
        stats.register("max", np.max)
        stats.register("min", np.min)
        
        hall_of_fame = tools.HallOfFame(3)
        
        # Track population history - SAVE EVERY GENERATION
        population_history = []
        
        # Initialize logbook
        logbook = tools.Logbook()
        logbook.header = ['gen', 'nevals'] + stats.fields
        
        # Evaluate initial population
        fitnesses = list(map(self.toolbox.evaluate, population))
        for ind, fit in zip(population, fitnesses):
            ind.fitness.values = fit
        
        hall_of_fame.update(population)
        record = stats.compile(population)
        logbook.record(gen=0, nevals=len(population), **record)
        print(logbook.stream)

        # Convergence trace — generation 0
        _n_true_evals += len(population)
        _convergence_trace.append({
            "n_true_evals": _n_true_evals,
            "best_fitness": float(hall_of_fame[0].fitness.values[0])})

        # Save initial population
        population_history.append([self.toolbox.clone(ind) for ind in population])
        
        # Evolution loop
        for gen in range(1, self.n_generations + 1):
            # Selection
            offspring = self.toolbox.select(population, len(population))
            offspring = list(map(self.toolbox.clone, offspring))
            
            # Crossover
            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < self.crossover_prob:
                    self.toolbox.mate(child1, child2)
                    del child1.fitness.values
                    del child2.fitness.values
            
            # Mutation
            for mutant in offspring:
                if random.random() < self.mutation_prob:
                    self.toolbox.mutate(mutant)
                    del mutant.fitness.values
            
            # Evaluate individuals with invalid fitness
            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            fitnesses = list(map(self.toolbox.evaluate, invalid_ind))
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit
            _n_true_evals += len(invalid_ind)  # track true CFD evaluations
            
            # Replace population
            population[:] = offspring
            
            # Update hall of fame and inject elites back (elitism)
            hall_of_fame.update(population)
            population[:len(hall_of_fame)] = [self.toolbox.clone(ind) for ind in hall_of_fame]
            
            # Update logbook
            record = stats.compile(population)
            logbook.record(gen=gen, nevals=len(invalid_ind), **record)
            print(logbook.stream)

            # Convergence trace — one entry per generation
            _convergence_trace.append({
                "n_true_evals": _n_true_evals,
                "best_fitness": float(hall_of_fame[0].fitness.values[0])})
            
            # Save population EVERY generation
            population_history.append([self.toolbox.clone(ind) for ind in population])
        
        # Get best individual
        best_individual = hall_of_fame[0]
        best_fitness = best_individual.fitness.values[0]
        
        print("\n" + "="*70)
        print("OPTIMIZATION COMPLETE")
        print("="*70)
        print(f"Best fitness: {best_fitness:.4f}")
        print(f"\nTop 3 sensor configurations:")
        for i, ind in enumerate(hall_of_fame):
            print(f"  Rank {i+1}: Fitness = {ind.fitness.values[0]:.4f}")
        
        # Prepare results
        results = {
            'best_config': list(best_individual),
            'best_fitness': best_fitness,
            'top_3_configs': [list(ind) for ind in hall_of_fame],
            'evolution_stats': logbook,
            'population_history': population_history,
            'final_population': population,
            'convergence_trace':   _convergence_trace,            # for comparison logger
            'optimization_time_s': _time.time() - _t_opt_start,  # wall-clock seconds
            'n_true_evals':        _n_true_evals,                 # total CFD calls
        }
        
        return best_individual, results
        
    
    
    def visualize_evolution(self, logbook):
        """Plot fitness evolution over generations"""
        gen = logbook.select("gen")
        avg_fitness = logbook.select("avg")
        max_fitness = logbook.select("max")
        min_fitness = logbook.select("min")
        
        plt.figure(figsize=(10, 6))
        plt.plot(gen, avg_fitness, 'b-', label='Average Fitness', linewidth=2)
        plt.plot(gen, max_fitness, 'g-', label='Max Fitness', linewidth=2)
        plt.fill_between(gen, min_fitness, max_fitness, alpha=0.2, color='blue')
        
        plt.xlabel('Generation', fontsize=12)
        plt.ylabel('Fitness', fontsize=12)
        plt.title('Genetic Algorithm Evolution', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('output/fig/ga_evolution.png', dpi=300)
        print("\n -- Evolution plot saved as 'output/fig/ga_evolution.png'")
        plt.close()
        
    def visualize_fitness_components(self, population_history, 
                                     filename='output/fig/ga_fitness_components.png'):
        """
        Plot evolution of individual fitness components over generations
        Uses actual evolved populations from history
        
        Args:
            population_history: List of populations at each generation (ALL generations)
            filename: Output file path
        """
        print("\n" + "="*70)
        print(" ANALYZING FITNESS COMPONENTS FROM POPULATION HISTORY")
        print("="*70)
        print(f"Analyzing {len(population_history)} generations...")
        
        # Track components over generations
        generations = []
        signal_diversity_avg = []
        detection_rate_avg = []
        coverage_avg = []
        speed_score_avg = []
        penalty_avg = []
        total_fitness_avg = []
        
        for gen, population in enumerate(population_history):
            generations.append(gen)
            
            # Calculate components for top 20% of population (for efficiency)
            sorted_pop = sorted(population, key=lambda ind: ind.fitness.values[0], reverse=True)
            top_individuals = sorted_pop[:max(1, len(sorted_pop) // 5)]
            
            gen_signal_diversity = []
            gen_detection = []
            gen_coverage = []
            gen_speed = []
            gen_penalty = []
            gen_total = []
            
            for individual in top_individuals:
                sensor_config = individual
                
                # Recalculate components
                total_detection_prob = 0
                total_signal_diversity = 0
                detection_times = []
                max_timesteps = self.scenarios[0]['concentration_timeseries'].shape[3]
                
                for scenario in self.scenarios:
                    timeseries_readings = self.extractor.extract_timeseries(sensor_config, scenario)
                    
                    if np.max(timeseries_readings) > self.facility.detection_threshold:
                        total_detection_prob += 1
                    
                    if np.std(timeseries_readings) > 0:
                        normalized_var = np.var(timeseries_readings) / (np.mean(timeseries_readings) + 1e-6)
                        total_signal_diversity += np.tanh(normalized_var)
                    
                    detected = False
                    for t in range(timeseries_readings.shape[1]):
                        if np.max(timeseries_readings[:, t]) > self.facility.detection_threshold:
                            detection_times.append(t)
                            detected = True
                            break
                    
                    if not detected:
                        detection_times.append(max_timesteps)
                
                detection_rate = total_detection_prob / len(self.scenarios)
                avg_signal_diversity = total_signal_diversity / len(self.scenarios)
                avg_detection_time = np.mean(detection_times)
                speed_score = 1.0 / (1.0 + avg_detection_time / (max_timesteps / 2))
                coverage_score = self._evaluate_coverage(sensor_config)
                penalty = self._calculate_penalties(sensor_config)
                
                alpha, beta, gamma, delta = 0.0, 0.35, 0.30, 0.35
                total_fitness = (alpha * avg_signal_diversity + 
                               beta * detection_rate + 
                               gamma * coverage_score + 
                               delta * speed_score - 
                               penalty)
                
                gen_signal_diversity.append(avg_signal_diversity)
                gen_detection.append(detection_rate)
                gen_coverage.append(coverage_score)
                gen_speed.append(speed_score)
                gen_penalty.append(penalty)
                gen_total.append(total_fitness)
            
            # Store generation averages
            signal_diversity_avg.append(np.mean(gen_signal_diversity))
            detection_rate_avg.append(np.mean(gen_detection))
            coverage_avg.append(np.mean(gen_coverage))
            speed_score_avg.append(np.mean(gen_speed))
            penalty_avg.append(np.mean(gen_penalty))
            total_fitness_avg.append(np.mean(gen_total))
            
            if gen % 10 == 0 or gen == len(population_history) - 1:
                print(f"  Generation {gen}: Analyzed top {len(top_individuals)} individuals")
        
        print(f"\n  Component analysis complete for all {len(generations)} generations")
        
        # Create single combined plot
        fig, ax = plt.subplots(figsize=(14, 8))
        
        alpha, beta, gamma, delta = 0.0, 0.35, 0.30, 0.35
        
        # Plot each component (weighted)
        ax.plot(generations, [alpha * mi for mi in signal_diversity_avg], 
               'b-', linewidth=2, label=f'Signal Diversity (α={alpha})', alpha=0.8)
        ax.plot(generations, [beta * dr for dr in detection_rate_avg], 
               'g-', linewidth=2, label=f'Detection Rate (β={beta})', alpha=0.8)
        ax.plot(generations, [gamma * cov for cov in coverage_avg], 
               '-', color='orange', linewidth=2, label=f'Coverage Score (γ={gamma})', alpha=0.8)
        ax.plot(generations, [delta * speed for speed in speed_score_avg], 
               '-', color='purple', linewidth=2, label=f'Speed Score (δ={delta})', alpha=0.8)
        ax.plot(generations, [-pen for pen in penalty_avg], 
               'r-', linewidth=2, label='Penalty (negative)', alpha=0.8)
        
        # Total fitness (thicker)
        ax.plot(generations, total_fitness_avg, 
               'k-', linewidth=3, label='Total Fitness (sum of components)', alpha=0.9)
        
        ax.set_xlabel('Generation', fontsize=13, fontweight='bold')
        ax.set_ylabel('Fitness Component Value (weighted)', fontsize=13, fontweight='bold')
        ax.set_title('Fitness Components Evolution Over Generations', 
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=10, loc='best', framealpha=0.9, ncol=2)
        ax.grid(True, alpha=0.3)
        
        # Add final values text box
        final_text = (
            f"Final Generation ({generations[-1]}):\n"
            f"────────────────────────\n"
            f"Signal Diversity:     {alpha * signal_diversity_avg[-1]:.4f}\n"
            f"Detection Rate:  {beta * detection_rate_avg[-1]:.4f}\n"
            f"Coverage:        {gamma * coverage_avg[-1]:.4f}\n"
            f"Speed:           {delta * speed_score_avg[-1]:.4f}\n"
            f"Penalty:         {-penalty_avg[-1]:.4f}\n"
            f"────────────────────────\n"
            f"Total Fitness:   {total_fitness_avg[-1]:.4f}"
        )
        
        ax.text(0.02, 0.98, final_text,
               transform=ax.transAxes,
               fontsize=9,
               verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9),
               family='monospace')
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n  Fitness components plot saved to '{filename}'")
        plt.close()
# ============================================================================
# PART 7: SENSOR VISUALIZATION
# ============================================================================

class SensorVisualization:
    """Visualize sensor configuration in 3D facility"""
    
    @staticmethod    
    def visualize_coverage_analysis(coverage_grid, sensor_config, x_grid, y_grid,
                                    facility_length=50, facility_width=30,
                                    filename: str = 'output/fig/coverage_analysis_visual.png'):
        """
        Create visual representation of coverage analysis
        filename: Output file path
        """
        print("\n" + "="*70)
        print(" CREATING COVERAGE VISUALIZATION")
        print("="*70)
        
        
        detection_radius = GEOMETRIC_DETECTION_RADIUS
        # Calculate statistics
        covered_points = np.sum(coverage_grid > 0)
        total_points = coverage_grid.size
        coverage_ratio = covered_points / total_points
        blind_area_ratio = 1.0 - coverage_ratio
            
        # Multiple coverage statistics
        single_coverage = np.sum(coverage_grid == 1) / total_points
        double_coverage = np.sum(coverage_grid >= 2) / total_points
        triple_coverage = np.sum(coverage_grid >= 3) / total_points
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # ========================================================================
        # LEFT PLOT: Coverage heatmap
        # ========================================================================
        X_grid, Y_grid = np.meshgrid(x_grid, y_grid, indexing='ij')
        
        im = ax1.contourf(X_grid, Y_grid, coverage_grid, 
                          levels=[0, 0.5, 1.5, 2.5, 3.5, 4.5], 
                          colors=['red', 'orange', 'yellow', 'lightgreen', 'darkgreen'],
                          alpha=0.6)
        
        # Add contour lines
        contour = ax1.contour(X_grid, Y_grid, coverage_grid, 
                             levels=[0.5, 1.5, 2.5], 
                             colors='black', linewidths=1.5)
        ax1.clabel(contour, inline=True, fontsize=10)
        
        # Plot sensors with coverage circles
        for i, (sx, sy, sz) in enumerate(sensor_config):
            # Sensor position
            ax1.plot(sx, sy, 'ko', markersize=15, markeredgecolor='white', 
                    markeredgewidth=2, zorder=10)
            ax1.text(sx, sy-2, f'S{i+1}', ha='center', fontsize=10, 
                    fontweight='bold', color='white',
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
            
            # Coverage circle
            circle = plt.Circle((sx, sy), detection_radius, fill=False, edgecolor='blue', 
                           linewidth=2, linestyle='--', alpha=0.5)
            ax1.add_patch(circle)
        
        # Identify blind spots (coverage = 0)
        blind_spot_mask = coverage_grid == 0
        if np.any(blind_spot_mask):
            blind_x = X_grid[blind_spot_mask]
            blind_y = Y_grid[blind_spot_mask]
            ax1.scatter(blind_x, blind_y, c='red', marker='X', s=50, 
                       edgecolors='darkred', linewidths=0.2, zorder=5,
                       label=' BLIND SPOTS')
        
        ax1.set_xlim([0, facility_length])
        ax1.set_ylim([0, facility_width])
        ax1.set_xlabel('Length (m)', fontsize=12)
        ax1.set_ylabel('Width (m)', fontsize=12)
        ax1.set_title('Coverage Heatmap\n(Number of sensors covering each location)', 
                     fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal')
        
        # Legend
        legend_elements = [
            mpatches.Patch(color='red', label='0 sensors (BLIND SPOT)'),
            mpatches.Patch(color='orange', label='1 sensor (No redundancy)'),
            mpatches.Patch(color='yellow', label='2 sensors (Adequate)'),
            mpatches.Patch(color='lightgreen', label='3 sensors (Excellent)'),
            mpatches.Patch(color='darkgreen', label='4- sensors (Over-covered)'),
            # mpatches.Patch(color='white', label='5+ sensors (Over-covered)'),
        ]
        # ax1.legend(handles=legend_elements, loc='upper right', fontsize=9)
        ax1.legend(handles=legend_elements, loc='upper left', 
               # bbox_to_anchor=(0.5, 1.15),  # (x, y) in axes coordinates
               ncol=2, fontsize=9, frameon=True)
        
        # ========================================================================
        # RIGHT PLOT: Coverage histogram
        # ========================================================================
        coverage_flat = coverage_grid.flatten()

        # Create bins centered on integers: 0, 1, 2, 3, 4, ...
        max_coverage = int(np.max(coverage_flat))
        bins = np.arange(0, max_coverage + 2) - 0.5  # [-0.5, 0.5, 1.5, 2.5, ...]
        counts, edges, patches = ax2.hist(coverage_flat, bins=bins, 
                                          edgecolor='black', linewidth=1.5)
        
        # Color bars based on coverage level
        colors = ['red', 'orange', 'yellow', 'lightgreen', 'darkgreen']
        for i, patch in enumerate(patches):
            patch.set_facecolor(colors[min(i, len(colors)-1)])
        
        # Set x-axis to show only integer values
        ax2.set_xticks(range(max_coverage + 1))
        ax2.set_xticklabels(range(max_coverage + 1))
        
        ax2.set_xlabel('Number of Sensors Covering Location', fontsize=12)
        ax2.set_ylabel('Number of Grid Points', fontsize=12)
        ax2.set_title('Coverage Distribution\n(How many locations have 0, 1, 2, 3,... sensors)', 
                     fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars (use integer positions for centering)
        for i in range(len(counts)):
            if counts[i] > 0:
                height = counts[i]
                pct = counts[i] / len(coverage_flat) * 100
                ax2.text(i, height, f'{int(counts[i])}\n({pct:.1f}%)', 
                        ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # bins = np.arange(-0.5, np.max(coverage_flat) + 1.5, 1)
        # counts, edges, patches = ax2.hist(coverage_flat, bins=bins, 
        #                                   edgecolor='black', linewidth=1.5)
        
        # # Color bars based on coverage level
        # colors = ['red', 'orange', 'yellow', 'lightgreen', 'darkgreen']
        # for i, patch in enumerate(patches):
        #     patch.set_facecolor(colors[min(i, len(colors)-1)])
        
        # ax2.set_xlabel('Number of Sensors Covering Location', fontsize=12)
        # ax2.set_ylabel('Number of Grid Points', fontsize=12)
        # ax2.set_title('Coverage Distribution\n(How many locations have 0, 1, 2, 3,... sensors)', 
        #              fontsize=12, fontweight='bold')
        # ax2.grid(True, alpha=0.3, axis='y')
        
        # # Add value labels on bars
        # for i, (count, edge) in enumerate(zip(counts, edges)):
        #     if count > 0:
        #         height = count
        #         pct = count / len(coverage_flat) * 100
        #         ax2.text(edge + 0.5, height, f'{int(count)}\n({pct:.1f}%)', 
        #                 ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Highlight zero coverage if exists
        # if coverage_flat[coverage_flat == 0].size > 0:
        #     zero_count = coverage_flat[coverage_flat == 0].size
        #     # ax2.axvline(0, color='red', linestyle='--', linewidth=3, 
        #     #            label=f' {zero_count} blind spots!')
        #     # ax2.legend(fontsize=11, loc='upper right')
        #     # Add an arrow annotation instead of a full vertical line
        #     ax2.annotate(f'Blind spots',
        #         xy=(0, 0), xytext=(0, zero_count*1.4),  # Point to zero, text above
        #         # arrowprops=dict(arrowstyle='->', color='red', lw=2),
        #         fontsize=10, color='red', fontweight='bold',
        #         ha='center')
        
        # Add statistics text box
        stats_text = (
                f"Coverage Statistics:\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"Covered Area:      {coverage_ratio*100:.1f}%\n"
                f"Blind Area:        {blind_area_ratio*100:.1f}%\n"
                f"\n"
                f"Coverage Redundancy:\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"Single Coverage:   {single_coverage*100:.1f}%\n"
                f"Double+ Coverage:   {double_coverage*100:.1f}%\n"
                f"Triple+ Coverage:  {triple_coverage*100:.1f}%\n"
                f"\n"
                f"Detection Radius:  {detection_radius:.1f}m\n"
                f"Number of Sensors: {len(sensor_config)}"
        )
            
        ax2.text(0.68, 0.98, stats_text,
                 transform=ax2.transAxes,
                 fontsize=10,
                 verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9),
                 family='monospace')
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n -- Coverage Visualization saved as '{filename}'")
        plt.close()    
    
    @staticmethod
    def plot_coverage_heatmap(facility: ParkingGarageFacility,
                             sensor_config: List[Tuple],
                             detection_radius: Optional[float] = None,
                             filename: str = 'output/fig/sensor_coverage_heatmap.png'):
        """
        Visualize sensor coverage and blind areas as heatmap
        
        Args:
            facility: Facility configuration
            sensor_config: List of sensor positions
            detection_radius: Sensor detection range (meters)
            filename: Output file path
        """
        if detection_radius is None:
            detection_radius = GEOMETRIC_DETECTION_RADIUS

        # Create fine grid for coverage calculation
        x_grid = np.linspace(0, facility.length, 100)
        y_grid = np.linspace(0, facility.width, 60)
        X, Y = np.meshgrid(x_grid, y_grid)
        
        # Calculate coverage at each grid point
        coverage = np.zeros_like(X)
        
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                x_point = X[i, j]
                y_point = Y[i, j]
                
                # Count how many sensors cover this point
                sensors_covering = 0
                for sx, sy, sz in sensor_config:
                    dist = np.sqrt((x_point - sx)**2 + (y_point - sy)**2)
                    if dist <= detection_radius:
                        sensors_covering += 1
                
                coverage[i, j] = sensors_covering
        
        # Calculate statistics
        covered_points = np.sum(coverage > 0)
        total_points = coverage.size
        coverage_ratio = covered_points / total_points
        blind_area_ratio = 1.0 - coverage_ratio
        
        # Multiple coverage statistics
        single_coverage = np.sum(coverage == 1) / total_points
        double_coverage = np.sum(coverage >= 2) / total_points
        triple_coverage = np.sum(coverage >= 3) / total_points
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
        
        # LEFT PLOT: Coverage heatmap
        im1 = ax1.contourf(X, Y, coverage, levels=[0, 1, 2, 3, 4, 5], 
                          cmap='RdYlGn', alpha=0.8, extend='max')
        
        # Draw facility boundary
        ax1.add_patch(plt.Rectangle((0, 0), facility.length, facility.width,
                                   fill=False, edgecolor='black', linewidth=2))
        
        # Draw columns
        for col_x, col_y in facility.columns:
            ax1.add_patch(plt.Rectangle((col_x-0.25, col_y-0.25), 0.5, 0.5,
                                       facecolor='gray', edgecolor='black', alpha=0.7))
        
        # Plot sensors with detection radius circles
        sensors_array = np.array(sensor_config)
        ax1.scatter(sensors_array[:, 0], sensors_array[:, 1],
                   c='red', marker='o', s=300, label='Sensors', 
                   edgecolors='black', linewidth=2, zorder=10)
        
        # Draw detection radius circles
        for sx, sy, sz in sensor_config:
            circle = plt.Circle((sx, sy), detection_radius, 
                               color='red', fill=False, linestyle='--', 
                               linewidth=1.5, alpha=0.6)
            ax1.add_patch(circle)
        
        # Annotate sensors
        for i, (x, y, z) in enumerate(sensor_config):
            ax1.text(x, y + 1.0, f'S{i+1}', fontsize=8, ha='center',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax1.set_xlabel('Length (m)', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Width (m)', fontsize=12, fontweight='bold')
        ax1.set_title('Sensor Coverage Map', fontsize=14, fontweight='bold')
        ax1.set_xlim([0, facility.length])
        ax1.set_ylim([0, facility.width])
        ax1.set_aspect('equal')
        ax1.grid(True, alpha=0.3)
        
        # Colorbar
        cbar1 = plt.colorbar(im1, ax=ax1)
        cbar1.set_label('Number of Sensors Covering Point', fontsize=11)
        
        # RIGHT PLOT: Binary coverage (covered vs blind)
        binary_coverage = (coverage > 0).astype(float)
        im2 = ax2.contourf(X, Y, binary_coverage, levels=[0, 0.5, 1], 
                          colors=['red', 'green'], alpha=0.6)
        
        # Draw facility and sensors
        ax2.add_patch(plt.Rectangle((0, 0), facility.length, facility.width,
                                   fill=False, edgecolor='black', linewidth=2))
        
        for col_x, col_y in facility.columns:
            ax2.add_patch(plt.Rectangle((col_x-0.25, col_y-0.25), 0.5, 0.5,
                                       facecolor='gray', edgecolor='black', alpha=0.7))
        
        ax2.scatter(sensors_array[:, 0], sensors_array[:, 1],
                   c='blue', marker='o', s=300, 
                   edgecolors='black', linewidth=2, zorder=10)
        
        ax2.set_xlabel('Length (m)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Width (m)', fontsize=12, fontweight='bold')
        ax2.set_title('Coverage vs Blind Areas', fontsize=14, fontweight='bold')
        ax2.set_xlim([0, facility.length])
        ax2.set_ylim([0, facility.width])
        ax2.set_aspect('equal')
        ax2.grid(True, alpha=0.3)
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='green', alpha=0.6, label='Covered Area'),
            Patch(facecolor='red', alpha=0.6, label='Blind Area')
        ]
        ax2.legend(handles=legend_elements, fontsize=11, loc='upper right')
        
        # Add statistics text box
        stats_text = (
            f"Coverage Statistics:\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"Covered Area:      {coverage_ratio*100:.1f}%\n"
            f"Blind Area:        {blind_area_ratio*100:.1f}%\n"
            f"\n"
            f"Coverage Redundancy:\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"Single Coverage:   {single_coverage*100:.1f}%\n"
            f"Double+ Coverage:   {double_coverage*100:.1f}%\n"
            f"Triple+ Coverage:  {triple_coverage*100:.1f}%\n"
            f"\n"
            f"Detection Radius:  {detection_radius:.1f}m\n"
            f"Number of Sensors: {len(sensor_config)}"
        )
        
        ax2.text(0.02, 0.98, stats_text,
                transform=ax2.transAxes,
                fontsize=10,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9),
                family='monospace')
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n -- Coverage heatmap saved as '{filename}'")
        print(f"  Coverage: {coverage_ratio*100:.1f}% | Blind Area: {blind_area_ratio*100:.1f}%")
        plt.close()
        
        return coverage_ratio, blind_area_ratio
    @staticmethod               
    def plot_3d_facility(facility: ParkingGarageFacility, 
                         sensor_config: List[Tuple],
                         leak_positions: List[Tuple] = None,
                         filename: str = 'sensor_layout_3d.png'):
        """Create 3D visualization of sensor placement"""
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot facility boundaries
        vertices = [
            [0, 0, 0], [facility.length, 0, 0],
            [facility.length, facility.width, 0], [0, facility.width, 0],
            [0, 0, facility.height], [facility.length, 0, facility.height],
            [facility.length, facility.width, facility.height], [0, facility.width, facility.height]
        ]
        
        # Draw edges
        edges = [
            [0, 1], [1, 2], [2, 3], [3, 0],  # Bottom
            [4, 5], [5, 6], [6, 7], [7, 4],  # Top
            [0, 4], [1, 5], [2, 6], [3, 7]   # Vertical
        ]
        
        for edge in edges:
            points = [vertices[edge[0]], vertices[edge[1]]]
            ax.plot3D(*zip(*points), 'k-', alpha=0.3, linewidth=1)
        
        # Plot columns
        for col_x, col_y in facility.columns:
            ax.plot3D([col_x, col_x], [col_y, col_y], [0, facility.height],
                     'gray', alpha=0.4, linewidth=3)
        
        # Plot sensors
        sensors_array = np.array(sensor_config)
        ax.scatter(sensors_array[:, 0], sensors_array[:, 1], sensors_array[:, 2],
                  c='red', marker='o', s=200, label='Sensors', edgecolors='black', linewidth=2)
        
        # Annotate sensor numbers
        for i, (x, y, z) in enumerate(sensor_config):
            ax.text(x, y, z + 0.1, f'S{i+1}', fontsize=8, weight='bold')
        
        # Plot potential leak positions if provided
        if leak_positions:
            leaks_array = np.array(leak_positions)
            ax.scatter(leaks_array[:, 0], leaks_array[:, 1], leaks_array[:, 2],
                      c='blue', marker='^', s=100, label='Leak Positions', alpha=0.6)
        
        # Labels and formatting
        ax.set_xlabel('Length (m)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Width (m)', fontsize=11, fontweight='bold')
        ax.set_zlabel('Height (m)', fontsize=11, fontweight='bold')
        ax.set_title(f'Optimized Sensor Layout ({facility.n_sensors} sensors)', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.legend(fontsize=10, loc='upper right')

        # Set equal aspect ratio to properly represent meters - explicitly set meter units
        # max_dim = max(facility.length, facility.width, facility.height)
        ax.set_xlim(0, facility.length)
        ax.set_ylim(0, facility.width)
        ax.set_zlim(0, facility.height)
        
        # Set viewing angle
        ax.view_init(elev=20, azim=45)
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n -- 3D layout saved as '{filename}'")
        plt.close()
    
    @staticmethod
    def plot_top_view(facility: ParkingGarageFacility, 
                      sensor_config: List[Tuple],
                      filename: str = 'output/fig/sensor_layout_top.png'):
        """Create top-view 2D plot"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Draw facility boundary
        ax.add_patch(plt.Rectangle((0, 0), facility.length, facility.width,
                                   fill=False, edgecolor='black', linewidth=2))
        
        # Draw columns
        for col_x, col_y in facility.columns:
            ax.add_patch(plt.Rectangle((col_x-0.25, col_y-0.25), 0.5, 0.5,
                                       facecolor='gray', alpha=0.5))
        
        # Plot sensors
        sensors_array = np.array(sensor_config)
        ax.scatter(sensors_array[:, 0], sensors_array[:, 1],
                  c='red', marker='o', s=300, label='Sensors', 
                  edgecolors='black', linewidth=2, zorder=10)
        
        # Annotate sensors
        for i, (x, y, z) in enumerate(sensor_config):
            ax.text(x + 0.5, y + 0.5, f'S{i+1}', fontsize=9, weight='bold')
        
        # Coverage circles 
        for x, y, z in sensor_config:
            circle = plt.Circle((x, y), GEOMETRIC_DETECTION_RADIUS, color='red', alpha=0.1,
                                label=f'Coverage Area ({GEOMETRIC_DETECTION_RADIUS:.2f}m radius)' if x == sensor_config[0][0] else "")
 
            ax.add_patch(circle)
        
        ax.set_xlabel('Length (m)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Width (m)', fontsize=12, fontweight='bold')
        ax.set_title('Sensor Layout (Top View)', fontsize=14, fontweight='bold')
        ax.set_xlim(-2, facility.length + 2)
        ax.set_ylim(-2, facility.width + 2)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300)
        print(f" -- Top view saved as '{filename}'")
        plt.close()



def evaluate_sensor_config_performance(facility: ParkingGarageFacility,
                                       sensor_config: List[Tuple],
                                       scenarios: List[Dict],
                                       extractor: SensorDataExtractor,
                                       detection_radius: Optional[float] = None):
    """
    Detailed performance evaluation of a sensor configuration
    
    This function can be used to compare different configurations or
    validate the optimized result.
    """
    print("\n" + "="*70)
    print(" DETAILED PERFORMANCE EVALUATION")
    print("="*70)
    
    results = {
        'detection_stats': {},
        'coverage_analysis': {},
        'sensor_utilization': [],
        'false_negative_scenarios': []
    }
    
    # 1. Detection performance by leak rate
    unique_leak_rates = sorted(set(scenario['leak_rate'] for scenario in scenarios))
    detection_by_rate = {rate: {'detected': 0, 'total': 0} for rate in unique_leak_rates}    
    
    for scenario in scenarios:
        leak_rate = scenario['leak_rate']
        timeseries = extractor.extract_timeseries(sensor_config, scenario)
        detected = np.max(timeseries) > facility.detection_threshold
        
        detection_by_rate[leak_rate]['total'] += 1
        if detected:
            detection_by_rate[leak_rate]['detected'] += 1
        else:
            results['false_negative_scenarios'].append({
                'scenario_id': scenario['id'],
                'leak_location': scenario['leak_location'],
                'leak_rate': leak_rate
            })
    
    print("\nDetection Rate by Leak Rate:")
    print("-" * 70)
    print(f"{'Leak Rate (g/s)':<20} {'Detected':<15} {'Total':<15} {'Rate (%)':<15}")
    print("-" * 70)
    for rate in unique_leak_rates:
        stats = detection_by_rate[rate]
        rate_pct = (stats['detected'] / stats['total'] * 100) if stats['total'] > 0 else 0
        print(f"{rate:<20.1f} {stats['detected']:<15} {stats['total']:<15} {rate_pct:<15.1f}")
    print("-" * 70)
    
    results['detection_stats'] = detection_by_rate
    
    # 2. Sensor utilization (how often each sensor triggers)
    sensor_triggers = np.zeros(len(sensor_config))
    
    for scenario in scenarios:
        timeseries = extractor.extract_timeseries(sensor_config, scenario)
        peak_readings = np.max(timeseries, axis=1)
        triggered = peak_readings > facility.detection_threshold
        sensor_triggers += triggered
    
    print("\nSensor Utilization:")
    print("-" * 70)
    print(f"{'Sensor ID':<15} {'Triggers':<15} {'Utilization (%)':<15}")
    print("-" * 70)
    for i, count in enumerate(sensor_triggers):
        util_pct = count / len(scenarios) * 100
        print(f"{'S' + str(i+1):<15} {int(count):<15} {util_pct:<15.1f}")
        results['sensor_utilization'].append({
            'sensor_id': i+1,
            'triggers': int(count),
            'utilization_pct': util_pct
        })
    print("-" * 70)
    
    # Save sensor utilization to CSV
    util_df = pd.DataFrame(results['sensor_utilization'])
    util_df.to_csv('output/data/sensor_utilization.csv', index=False)
    print(f"\n -- Sensor utilization saved to 'output/data/sensor_utilization.csv'")
    
    # 3. Spatial coverage analysis
    print("\nSpatial Coverage Analysis:")
    print("-" * 70)
    
    if detection_radius is None:
        detection_radius = GEOMETRIC_DETECTION_RADIUS

    # Define grid for coverage check (can be different from CFD grid)
    x_grid = np.linspace(0, facility.length, 100)
    y_grid = np.linspace(0, facility.width, 60)
    coverage_grid = np.zeros((len(x_grid), len(y_grid)))
    
    for i, x in enumerate(x_grid):
        for j, y in enumerate(y_grid):
            # Count sensors within geometric detection radius
            sensors_nearby = 0
            for sx, sy, sz in sensor_config:
                dist = np.sqrt((x - sx)**2 + (y - sy)**2)
                if dist <= detection_radius:
                    sensors_nearby += 1
            coverage_grid[i, j] = sensors_nearby
    
    avg_coverage = np.mean(coverage_grid)
    min_coverage = np.min(coverage_grid)
    max_coverage = np.max(coverage_grid)
    
    print(f"Average sensors per location: {avg_coverage:.2f}")
    print(f"Minimum coverage: {int(min_coverage)} sensors")
    print(f"Maximum coverage: {int(max_coverage)} sensors")
    
    # Percentage of area with adequate coverage (≥2 sensors)
    adequate_coverage = np.sum(coverage_grid >= 2) / coverage_grid.size * 100
    zero_coverage = np.sum(coverage_grid == 0) / coverage_grid.size * 100
    print(f"Area with ≥2 sensors: {adequate_coverage:.1f}%")
    print(f"Area with 0 sensors (BLIND SPOTS): {zero_coverage:.1f}%")
    print("-" * 70)
    
    if min_coverage == 0:
        print("  WARNING: min_coverage = 0")
        print("    This means at least one location has NO sensor coverage!")
        print("    There are BLIND SPOTS in the facility.")
        print("\n    Possible reasons:")
        print("    1. Not enough sensors (need more)")
        print("    2. Poor sensor placement (sensors clustered)")
        print("    3. Large facility with limited sensor budget")
        print("\n      This is a PROBLEM for safety-critical applications!")
    elif min_coverage == 1:
        print("  CAUTION: min_coverage = 1")
        print("    All areas covered, but some locations have only ONE sensor")
        print("    No redundancy - if that sensor fails, blind spot created")
        print("\n    Consider: Adding sensors or repositioning for redundancy")
    else:
        print(" -- GOOD: min_coverage ≥ 2")
        print("    All locations have redundant coverage (≥2 sensors)")
        print("    Single sensor failure won't create blind spots")
    print("-" * 70)
    
    results['coverage_analysis'] = {
        'avg_coverage': avg_coverage,
        'min_coverage': int(min_coverage),
        'max_coverage': int(max_coverage),
        'adequate_coverage_pct': adequate_coverage
    }
    

    return results, coverage_grid, x_grid, y_grid


def generate_random_config(num_sensors=15, min_dist=2.0, garage_dims=(50.0, 30.0), z_range=(2.7, 2.9)):
    config = []
    use_fixed_z = z_range is None
    while len(config) < num_sensors:
        x = np.random.uniform(0, garage_dims[0])
        y = np.random.uniform(0, garage_dims[1])
        if use_fixed_z:
            z = 2.75
        else:
            z = np.random.uniform(z_range[0], z_range[1])
        candidate = (np.float64(x), np.float64(y), np.float64(z))
        
        # Check min distance in x-y plane
        too_close = False
        for pos in config:
            dist = np.sqrt((x - pos[0])**2 + (y - pos[1])**2)
            if dist < min_dist:
                too_close = True
                break
        
        if not too_close:
            config.append(candidate)
    
    return config


# ============================================================================
# TIMING ANALYSIS MODULE 
# ============================================================================

class DetectionTimingAnalyzer:
    """
    Analyze detection timing for sensor configurations
    
    This runs ONCE at the end of GA optimization, not during fitness evaluation.
    Uses full transient data to compute timing metrics.
    """
    
    def __init__(self, extractor, detection_threshold: float = 0.001):
        self.extractor = extractor
        self.detection_threshold = detection_threshold
    
    def analyze_timing(self, sensor_config: List[Tuple], 
                      scenarios: List[Dict],
                      timestep_seconds: float = 1.0) -> Dict:
        """
        Compute detection timing metrics for a sensor configuration
        
        Args:
            sensor_config: List of (x, y, z) sensor positions
            scenarios: CFD scenarios with timeseries data
            timestep_seconds: Time interval between CFD timesteps (default 1s)
            
        Returns:
            Dict with timing statistics
        """
        print("\n" + "="*70)
        print(" DETECTION TIMING ANALYSIS")
        print("="*70)
        print(f"Analyzing {len(scenarios)} scenarios with transient data...")
        print(f"Timestep interval: {timestep_seconds}s")
        
        results = {
            'scenario_timings': [],
            'detection_times': [],  # Time to first detection (any sensor)
            'detection_rates_by_time': {},  # Detection rate at each timestep
            'fastest_sensor_per_scenario': [],
            'average_detection_time': 0,
            'median_detection_time': 0,
            'worst_case_time': 0
        }
        
        for scenario in scenarios:
            # Extract timeseries for all sensors
            timeseries = self.extractor.extract_timeseries(sensor_config, scenario)
            n_sensors, n_timesteps = timeseries.shape
            
            # Find first detection time (any sensor exceeds threshold)
            detection_timestep = None
            detecting_sensor = None
            
            for t in range(n_timesteps):
                readings_at_t = timeseries[:, t]
                if np.max(readings_at_t) > self.detection_threshold:
                    detection_timestep = t
                    detecting_sensor = np.argmax(readings_at_t)
                    break
            
            if detection_timestep is not None:
                detection_time_seconds = detection_timestep * timestep_seconds
                results['detection_times'].append(detection_time_seconds)
                results['scenario_timings'].append({
                    'scenario_id': scenario['id'],
                    'leak_rate': scenario['leak_rate'],
                    'leak_location': scenario['leak_location'],
                    'detection_time_s': detection_time_seconds,
                    'detection_timestep': detection_timestep,
                    'first_sensor': detecting_sensor + 1
                })
                results['fastest_sensor_per_scenario'].append(detecting_sensor + 1)
            else:
                # No detection in entire simulation
                results['detection_times'].append(np.inf)
                results['scenario_timings'].append({
                    'scenario_id': scenario['id'],
                    'leak_rate': scenario['leak_rate'],
                    'leak_location': scenario['leak_location'],
                    'detection_time_s': np.inf,
                    'detection_timestep': None,
                    'first_sensor': None
                })
        
        # Compute statistics (excluding non-detections)
        detected_times = [t for t in results['detection_times'] if t != np.inf]
        
        if detected_times:
            results['average_detection_time'] = np.mean(detected_times)
            results['median_detection_time'] = np.median(detected_times)
            results['worst_case_time'] = np.max(detected_times)
            results['best_case_time'] = np.min(detected_times)
            results['std_detection_time'] = np.std(detected_times)
        
        # Detection rate by time
        n_scenarios = len(scenarios)
        for t in range(scenarios[0]['concentration_timeseries'].shape[3]):
            time_s = t * timestep_seconds
            detected_by_time_t = sum(1 for dt in results['detection_times'] 
                                    if dt <= time_s)
            results['detection_rates_by_time'][time_s] = detected_by_time_t / n_scenarios
        
        # Print summary
        print("\n" + "-"*70)
        print("TIMING STATISTICS")
        print("-"*70)
        print(f"Scenarios with detection: {len(detected_times)}/{n_scenarios} "
              f"({len(detected_times)/n_scenarios*100:.1f}%)")
        if detected_times:
            print(f"Average detection time:   {results['average_detection_time']:.1f}s")
            print(f"Median detection time:    {results['median_detection_time']:.1f}s")
            print(f"Best case (fastest):      {results['best_case_time']:.1f}s")
            print(f"Worst case (slowest):     {results['worst_case_time']:.1f}s")
            print(f"Std deviation:            {results['std_detection_time']:.1f}s")
        print("-"*70)
        
        return results
    
    def save_timing_report(self, timing_results: Dict, filename: str = 'output/data/timing_analysis.csv'):
        """Save detailed timing report to CSV"""
        df = pd.DataFrame(timing_results['scenario_timings'])
        df.to_csv(filename, index=False)
        print(f"\n -- Timing report saved to '{filename}'")
        return df
    
    def plot_timing_distribution(self, timing_results: Dict, 
                                filename: str = 'output/fig/detection_timing_distribution.png'):
        """Plot detection time distribution"""
        import matplotlib.pyplot as plt
        
        detected_times = [t for t in timing_results['detection_times'] if t != np.inf]
        
        if not detected_times:
            print("  No detections to plot")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # LEFT: Histogram of detection times
        ax1.hist(detected_times, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
        ax1.axvline(timing_results['average_detection_time'], color='red', 
                   linestyle='--', linewidth=2, label=f"Mean: {timing_results['average_detection_time']:.1f}s")
        ax1.axvline(timing_results['median_detection_time'], color='green', 
                   linestyle='--', linewidth=2, label=f"Median: {timing_results['median_detection_time']:.1f}s")
        ax1.set_xlabel('Detection Time (seconds)', fontsize=12)
        ax1.set_ylabel('Number of Scenarios', fontsize=12)
        ax1.set_title('Distribution of Detection Times', fontsize=13, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # RIGHT: Cumulative detection rate over time
        times = sorted(timing_results['detection_rates_by_time'].keys())
        rates = [timing_results['detection_rates_by_time'][t] * 100 for t in times]
        
        ax2.plot(times, rates, linewidth=2.5, color='steelblue', marker='o', markersize=4)
        ax2.axhline(95, color='red', linestyle='--', alpha=0.5, label='95% Detection Target')
        ax2.set_xlabel('Time (seconds)', fontsize=12)
        ax2.set_ylabel('Cumulative Detection Rate (%)', fontsize=12)
        ax2.set_title('Detection Rate Over Time', fontsize=13, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 105])
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f" -- Timing distribution plot saved to '{filename}'")
        plt.close()

    def plot_detection_rate_comparison(self, 
                                       timing_results_dict: Dict[str, Dict],
                                       filename: str = 'output/fig/detection_rate_comparison.png'):
        """
        Plot detection rate over time for multiple configurations on the same plot
        
        Args:
            timing_results_dict: Dict of {'config_name': timing_results}
                                e.g., {'GA Optimized': timing_results_ga,
                                       'Uniform Grid': timing_results_uniform,
                                       'Random': timing_results_random}
            filename: Output file path
        """
        import matplotlib.pyplot as plt
        
        print("\n" + "="*70)
        print(" DETECTION RATE COMPARISON PLOT")
        print("="*70)
        
        fig, ax = plt.subplots(figsize=(12, 7))
        
        colors = {'GA Optimized': 'steelblue', 
                  'Uniform Grid': 'orange', 
                  'Random': 'green'}
        markers = {'GA Optimized': 'o', 
                   'Uniform Grid': 's', 
                   'Random': '^'}
        
        for config_name, timing_results in timing_results_dict.items():
            times = sorted(timing_results['detection_rates_by_time'].keys())
            rates = [timing_results['detection_rates_by_time'][t] * 100 for t in times]
            
            ax.plot(times, rates, 
                   linewidth=2.5, 
                   color=colors.get(config_name, 'gray'),
                   marker=markers.get(config_name, 'o'),
                   markersize=6,
                   markevery=max(1, len(times)//20),  # Show ~20 markers
                   label=config_name,
                   alpha=0.8)
        
        # Add reference lines
        ax.axhline(95, color='red', linestyle='--', alpha=0.5, 
                  linewidth=2, label='95% Detection Target')
        ax.axhline(100, color='black', linestyle=':', alpha=0.3, linewidth=1)
        
        ax.set_xlabel('Time (seconds)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Cumulative Detection Rate (%)', fontsize=13, fontweight='bold')
        ax.set_title('Detection Rate Over Time - Configuration Comparison', 
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=11, loc='lower right', framealpha=0.9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 105])
        ax.set_xlim([min(times), max(times)])
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n  Detection rate comparison plot saved to '{filename}'")
        plt.close()

# ============================================================================
# PART 8: MAIN EXECUTION
# ============================================================================

def main():
    """Main execution pipeline"""
    global GEOMETRIC_DETECTION_RADIUS

    # Wall-clock timers for comparison logger
    _t0          = _time.time()
    _t_data_done = None
    # ========================================================================
    # Random seed — fixes all stochastic components for full reproducibility:
    #   random      : DEAP GA operators (crossover, mutation, selection)
    #   numpy       : probabilistic scenario sampling
    # Change RANDOM_SEED to explore different solutions; run GA multiple times
    # with different seeds and pick the best fitness [42, 123, 456, 789, 999].
    # ========================================================================
    RANDOM_SEED = 888
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    print(f"\n Using fixed random seed: {RANDOM_SEED}")
    print("This run will produce IDENTICAL results every time\n")
    # ========================================================================
    
    print("\n" + "="*70)
    print(" SENSOR OPTIMIZATION FOR H2 UNDERGROUND PARKING GARAGE")
    print("="*70)
    
    
    # Step 1: Initialize facility
    print("\n[1/6] Initializing facility configuration...")
    scenarios, train_scens, val_scens, test_scens, facility = CFDDataGenerator()
    _t_data_done = _time.time()  # data loading complete

    print(f" -- Facility: {facility.length}m × {facility.width}m × {facility.height}m")
    print(f" -- Number of sensors to optimize: {facility.n_sensors}")
    print(f" -- Number of columns: {len(facility.columns)}")
    GEOMETRIC_DETECTION_RADIUS = compute_detection_radius_from_cfd(
        scenarios=scenarios,
        detection_threshold=facility.detection_threshold,
        reference_time_s=10.0,
        z_strategy="ceiling",
        exceedance_distance_percentile=50.0,
        scenario_aggregation_percentile=50.0,
    )
    print(f" -- Calibrated geometric detection radius: {GEOMETRIC_DETECTION_RADIUS:.2f} m")
    print(" -- Saved to output/data/calibrated_detection_radius.json")
    
    # Step 2: Load CFD data
    print("\n[2/6] Generating CFD scenarios...")
    print(f" -- Total scenarios: {len(scenarios)}")

    # Step 3: Initialize sensor data extractor
    print("\n[3/7] Initializing sensor data extractor...")
    extractor = SensorDataExtractor(scenarios)
    print(" -- Extractor ready")
 
    # Step 4: Run genetic algorithm optimization
    print("\n[4/7] Setting up genetic algorithm...")
    optimizer = SensorOptimizationGA(
        facility, scenarios, extractor,
        detection_radius=GEOMETRIC_DETECTION_RADIUS
    )

    
    print("\n[5/7] Running optimization (this may take 2-4 hours)...")
    best_config, results = optimizer.run_optimization()

    # Step 5: Save time series data with optimized sensors
    print("\n[5.5/7] Saving sample time series data with optimized sensors...")
    extractor.save_sample_timeseries_data(best_config, n_samples=5)
    
    ###########################################################################
    ### TIMING ENHANCEMENT  ###
    print("\n[5.5/7] Analyzing detection timing with transient data...")
    timing_analyzer = DetectionTimingAnalyzer(extractor, detection_threshold=facility.detection_threshold)
    
    # Run timing analysis on best configuration
    timing_results = timing_analyzer.analyze_timing(
        sensor_config=best_config,
        scenarios=scenarios,
        timestep_seconds=1.0  # Adjust based on your CFD timestep, defoult 1s
    )
    # Save timing report
    timing_df = timing_analyzer.save_timing_report(timing_results)
    # Plot timing distribution
    timing_analyzer.plot_timing_distribution(timing_results,filename='output/fig/detection_timing_distribution.png')  
    # ###########################################################################
    
    # Step 6: Visualize results
    print("\n[6/7] Creating sensor layout visualizations...")
    
    # Plot evolution
    optimizer.visualize_evolution(results['evolution_stats'])
    # Plot fitness components (single combined plot, all generations)
    print("\n[6/7] Analyzing fitness components evolution...")
    optimizer.visualize_fitness_components(
        population_history=results['population_history'],
        filename='output/fig/ga_fitness_components.png'
    )

    # Optional: Run detailed performance evaluation
    print("\n\nRunning detailed performance evaluation...")
    performance,coverage_grid,x_grid, y_grid = evaluate_sensor_config_performance(
            facility, best_config, scenarios, extractor, detection_radius=GEOMETRIC_DETECTION_RADIUS
        )
    
    
    # Merge timing results into performance dict
    performance['timing_analysis'] = {
        'average_detection_time_s': timing_results['average_detection_time'],
        'median_detection_time_s': timing_results['median_detection_time'],
        'worst_case_time_s': timing_results['worst_case_time'],
        'best_case_time_s': timing_results.get('best_case_time', 0)
    }
    
    # Save performance report
    with open('output/data/performance_report.json', 'w') as f:
        json.dump(performance, f, indent=2)
    print("\n -- Performance report saved to 'output/data/performance_report.json'")  
 
    # Plot coverage heatmap (default)
    SensorVisualization.visualize_coverage_analysis(
        coverage_grid, best_config, 
        x_grid, y_grid, 
        facility_length=facility.length, facility_width=facility.width,
        filename='output/fig/coverage_analysis_visual.png'
    )
    # Plot coverage heatmap (optional)
    coverage_ratio, blind_ratio = SensorVisualization.plot_coverage_heatmap(
        facility,
        best_config,
        detection_radius=GEOMETRIC_DETECTION_RADIUS,
        filename='output/fig/sensor_coverage_heatmap.png'
    )
    
    ###########################################################################
    # Two Baseline Sensor Configurations (random and uniform)for comparison  
    
    # 15 sensors    
    uniform_config = [
        (np.float64(5.0), np.float64(5.0), np.float64(2.75)),
        (np.float64(15.0), np.float64(5.0), np.float64(2.75)),
        (np.float64(25.0), np.float64(5.0), np.float64(2.75)),
        (np.float64(35.0), np.float64(5.0), np.float64(2.75)),
        (np.float64(45.0), np.float64(5.0), np.float64(2.75)),
        (np.float64(5.0), np.float64(15.0), np.float64(2.75)),
        (np.float64(15.0), np.float64(15.0), np.float64(2.75)),
        (np.float64(25.0), np.float64(15.0), np.float64(2.75)),
        (np.float64(35.0), np.float64(15.0), np.float64(2.75)),
        (np.float64(45.0), np.float64(15.0), np.float64(2.75)),
        (np.float64(5.0), np.float64(25.0), np.float64(2.75)),
        (np.float64(15.0), np.float64(25.0), np.float64(2.75)),
        (np.float64(25.0), np.float64(25.0), np.float64(2.75)),
        (np.float64(35.0), np.float64(25.0), np.float64(2.75)),
        (np.float64(45.0), np.float64(25.0), np.float64(2.75))
    ] 
    
    
    performance_uniform,coverage_grid_uniform,x_grid_uniform, y_grid_uniform = evaluate_sensor_config_performance(
            facility, uniform_config, scenarios, extractor, detection_radius=GEOMETRIC_DETECTION_RADIUS
        )
    # Plot coverage heatmap (default)
    SensorVisualization.visualize_coverage_analysis(
        coverage_grid_uniform, uniform_config, 
        x_grid_uniform, y_grid_uniform, 
        facility_length=facility.length, facility_width=facility.width,
        filename='output/fig/coverage_analysis_visual_uniform.png'
    )
    # Plot coverage heatmap (optional)
    coverage_ratio_uniform, blind_ratio_uniform = SensorVisualization.plot_coverage_heatmap(
        facility,
        uniform_config,
        detection_radius=GEOMETRIC_DETECTION_RADIUS,
        filename='output/fig/sensor_coverage_heatmap_uniform.png'
    )
    
    # Run timing analysis on Baseline configuration
    timing_results_uniform = timing_analyzer.analyze_timing(
        sensor_config=uniform_config,
        scenarios=scenarios,
        timestep_seconds=1.0  # Adjust based on your CFD timestep, defoult 1s
    )
    # Plot timing distribution
    timing_analyzer.plot_timing_distribution(timing_results_uniform,filename='output/fig/detection_timing_distribution_uniform.png')  
    
    ###########################################################################
    random_config = generate_random_config(z_range=None)  # Use fixed z=2.5
    performance_random,coverage_grid_random,x_grid_random, y_grid_random = evaluate_sensor_config_performance(
            facility, random_config, scenarios, extractor, detection_radius=GEOMETRIC_DETECTION_RADIUS
        )
    # Plot coverage heatmap (default)
    SensorVisualization.visualize_coverage_analysis(
        coverage_grid_random, random_config, 
        x_grid_random, y_grid_random, 
        facility_length=facility.length, facility_width=facility.width,
        filename='output/fig/coverage_analysis_visual_random.png'
    )
    # Plot coverage heatmap (optional)
    coverage_ratio_random, blind_ratio_random = SensorVisualization.plot_coverage_heatmap(
        facility,
        random_config,
        detection_radius=GEOMETRIC_DETECTION_RADIUS,
        filename='output/fig/sensor_coverage_heatmap_random.png'
    )    
    
    # Run timing analysis on Baseline configuration
    timing_results_random = timing_analyzer.analyze_timing(
        sensor_config=random_config,
        scenarios=scenarios,
        timestep_seconds=1.0  # Adjust based on your CFD timestep, defoult 1s
    )
    # Plot timing distribution
    timing_analyzer.plot_timing_distribution(timing_results_random,filename='output/fig/detection_timing_distribution_random.png')  
    
    ###########################################################################
    print("\n[6.5/7] Creating detection rate comparison plot...")
    timing_analyzer.plot_detection_rate_comparison(
        timing_results_dict={
            'GA Optimized': timing_results,
            'Uniform Grid': timing_results_uniform,
            'Random': timing_results_random
        },
        filename='output/fig/detection_rate_comparison.png'
    )    
    
    ###########################################################################
    # === Compare Fitness Values of All Configurations ===
    print("\n" + "="*70)
    print(" FITNESS VALUE COMPARISON")
    print("="*70)
    
    fitness_best     = optimizer.evaluate_fitness(best_config)[0]
    fitness_uniform  = optimizer.evaluate_fitness(uniform_config)[0]
    fitness_random   = optimizer.evaluate_fitness(random_config)[0]
    
    print(f"{'Configuration':<20} {'Fitness Score':<15} {'Relative to Best'}")
    print("-" * 70)
    print(f"{'GA Optimized':<20} {fitness_best:<15.4f} {'100.0%':>15}")
    print(f"{'Uniform Grid':<20} {fitness_uniform:<15.4f} {100*fitness_uniform/fitness_best:>14.1f}%")
    print(f"{'Random Placement':<20} {fitness_random:<15.4f} {100*fitness_random/fitness_best:>14.1f}%")
    print("-" * 70)
    print("Higher fitness = better (due to maximization objective)")  

    ###########################################################################    
    
    # Plot 3D sensor layout
    leak_positions = [scenario['leak_location'] for scenario in scenarios]
    SensorVisualization.plot_3d_facility(
        facility, 
        best_config, 
        leak_positions,
        filename='output/fig/sensor_layout_3d.png'
    )
    
    # Plot top view
    SensorVisualization.plot_top_view(
        facility,
        best_config,
        filename='output/fig/sensor_layout_top.png'
    )
    
    # Step 7: Save results
    print("\n[7/7] Saving optimization results...")
    
    # Save best configuration to JSON
    output_data = {
        'facility': {
            'length': facility.length,
            'width': facility.width,
            'height': facility.height,
            'n_sensors': facility.n_sensors
        },
        'best_sensor_configuration': [
            {'sensor_id': i+1, 'x': x, 'y': y, 'z': z}
            for i, (x, y, z) in enumerate(best_config)
        ],
        'fitness': results['best_fitness'],
        'optimization_parameters': {
            'population_size': optimizer.population_size,
            'n_generations': optimizer.n_generations,
            'n_scenarios': len(scenarios)
        }
    }
    
    with open('output/data/optimal_sensor_config.json', 'w') as f:
        json.dump(output_data, f, indent=2)
    print(" -- Configuration saved to 'output/data/optimal_sensor_config.json'")
    
    # Save full results with pickle (includes evolution history)
    with open('output/data/optimization_results_full.pkl', 'wb') as f:
        pickle.dump(results, f)
    print(" -- Full results saved to 'output/data/optimization_results_full.pkl'")
    
    # Save optimizer object (for later inspection)
    optimizer_data = {
        'population_size': optimizer.population_size,
        'n_generations': optimizer.n_generations,
        'crossover_prob': optimizer.crossover_prob,
        'mutation_prob': optimizer.mutation_prob
    }
    with open('output/data/optimizer_config.json', 'w') as f:
        json.dump(optimizer_data, f, indent=2)
    print(" -- Optimizer config saved to 'output/data/optimizer_config.json'")
    
    # Print summary table
    print("\n" + "="*70)
    print(" OPTIMIZATION RESULTS SUMMARY")
    print("="*70)
    print(f"\nBest Fitness Score: {results['best_fitness']:.4f}\n")
    print("Optimal Sensor Positions:")
    print("-" * 70)
    print(f"{'Sensor ID':<12} {'X (m)':<12} {'Y (m)':<12} {'Z (m)':<12}")
    print("-" * 70)
    for i, (x, y, z) in enumerate(best_config):
        print(f"{'S' + str(i+1):<12} {x:<12.2f} {y:<12.2f} {z:<12.2f}")
    print("-" * 70)
    
    # Performance metrics
    print("\nPerformance Evaluation:")
    print("-" * 70)
    
    # Evaluate detection rate on test scenarios
    detection_count = 0
    for scenario in scenarios[:50]:  # Test on subset
        readings = extractor.extract_readings(best_config, scenario)
        if np.max(readings) > facility.detection_threshold:
            detection_count += 1
    
    detection_rate = detection_count / 50 * 100
    print(f"Detection Rate: {detection_rate:.1f}%")
    print(f"Number of Sensors: {len(best_config)}")
    print(f"Min Sensor Spacing: {facility.min_sensor_spacing} m")
    print(f"Sensor Height Range: {facility.sensor_height_range[0]}-{facility.sensor_height_range[1]} m")
    print("-" * 70)
    
    ###########################################################################   
    
    print("\n -- ALL TASKS COMPLETED SUCCESSFULLY!")
    print("\n" + "="*70)
    print(" FILES GENERATED")
    print("="*70)
    print("\n Main Output Directory: output/")
    print("\n1. Sensor Configuration:")
    print("   ├─ optimal_sensor_config.json       - Sensor coordinates (JSON)")
    print("   └─ optimization_results_full.pkl    - Complete results (Pickle)")
    print("\n2. CFD Data (output/data/):")
    print("   ├─ cfd_scenarios.h5                 - Full CFD data (HDF5, compressed)")
    print("   ├─ scenario_metadata.csv            - Scenario summary (Excel-compatible)")
    print("   ├─ extractor_info.json              - Extractor configuration")
    print("   ├─ optimizer_config.json            - GA parameters")
    print("   └─ timeseries_scenario_*.csv        - Sample time series (5 files)")
    print("\n3. Visualizations:")
    print("   ├─ ga_evolution.png                 - Fitness evolution plot")
    print("   ├─ sensor_layout_3d.png             - 3D sensor layout")
    print("   ├─ sensor_layout_top.png            - Top view layout")
    print("   ├─ sensor_coverage_analysis.png     - Sensor coverage perfomance")
    print("   ├─ sensor_coverage_heatmap.png      - Sensor coverage perfomance")
    print("   └─ cfd_visualizations/              - CFD plots (10+ images)")
    print("       ├─ scenario_*_timeseries.png    - Temporal evolution")
    print("       └─ scenario_*_vertical_slice.png - Vertical cross-sections")
    print("\n" + "="*70)
    print("\n HOW TO INSPECT LARGE VARIABLES:")
    print("="*70)
    print("\n1. CFD Scenarios (too large for Spyder Variable Explorer):")
    print("   - Use HDFView (free): Download from https://www.hdfgroup.org/")
    print("   - Or Python: ")
    print("     import h5py")
    print("     f = h5py.File('output/data/cfd_scenarios.h5', 'r')")
    print("     scenario_0 = f['scenarios/scenario_0']['concentration_field'][:]")
    print("\n2. Scenario Metadata:")
    print("   - Open 'output/data/scenario_metadata.csv' in Excel or Pandas")
    print("   - View all 300 scenarios with leak parameters")
    print("\n3. Time Series Data:")
    print("   - Open CSV files in Excel: output/data/timeseries_scenario_*.csv")
    print("   - Each row = time step, each column = sensor reading")
    print("\n4. Optimization Results:")
    print("   - JSON files can be opened in any text editor")
    print("   - Pickle files: Load with pickle.load() in Python")
    print("\n" + "="*70)
    
    # ── Standardised comparison output ──────────────────────────────────────
    _t_total = _time.time() - _t0
    _t_data  = (_t_data_done - _t0) if _t_data_done else 0
    _t_opt   = results.get('optimization_time_s', 0)

    _n_detected = len([t for t in timing_results['detection_times']
                       if t != float('inf')])
    _fc = {
        "detection_rate":  _n_detected / max(len(scenarios), 1),
        "speed_score":     results['best_fitness'],
        "coverage_score":  performance.get('coverage_analysis', {}).get(
                               'adequate_coverage_pct', 0) / 100,
        "fitness":         results['best_fitness'],
    }

    _save_cmp(
        method             = "GA",
        sensor_config      = best_config,
        scenarios          = scenarios,
        facility           = facility,
        detection_radius   = GEOMETRIC_DETECTION_RADIUS,
        fitness_components = _fc,
        convergence_trace  = results['convergence_trace'],
        runtime_s          = {
            "total":        _t_total,
            "data_loading": _t_data,
            "optimization": _t_opt,
            "validation":   0,
        },
        true_cfd_evals     = {
            "total":        results['n_true_evals'],
            "training":     0,
            "optimization": results['n_true_evals'],
            "validation":   0,
        },
    )
    # ────────────────────────────────────────────────────────────────────────

    return facility, scenarios, train_scens, val_scens, test_scens, extractor, optimizer, best_config, results, timing_results


# ============================================================================
# EXECUTION
# ============================================================================

if __name__ == "__main__":
    start_terminal_logging()
    # Run main optimization
    # facility, scenarios, extractor, optimizer, best_config, results, timing_results = main()
    facility, scenarios, train_scens, val_scens, test_scens, extractor, optimizer, best_config, results, timing_results = main()
  
