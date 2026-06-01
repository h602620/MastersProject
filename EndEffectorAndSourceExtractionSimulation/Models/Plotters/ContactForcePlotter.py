import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Add the Helpers directory to the path
helpers_path = Path(__file__).parent.parent.parent / 'Helpers' / 'Plot_Helpers'
sys.path.insert(0, str(helpers_path))

from Helpers.Plot_Helpers.make_plots import plot_simulation_data


class ContactForcePlotter:
    """
    Plotter for analyzing contact forces between body pairs from collision CSV files.
    """
    
    def __init__(self, csv_path):
        """
        Initialize the plotter with a collision CSV file.
        
        Parameters:
        -----------
        csv_path : str or Path
            Path to the collision CSV file
        """
        self.csv_path = Path(csv_path)
        self.df = pd.read_csv(csv_path)
        print(f"Loaded collision data: {len(self.df)} contact events")
        print(f"Unique body pairs: {self._get_unique_pairs()}")
    
    def _get_unique_pairs(self):
        """Get all unique body pair combinations in the data."""
        pairs = self.df[['body1', 'body2']].drop_duplicates()
        return list(zip(pairs['body1'], pairs['body2']))
    
    def _filter_contact_pair(self, body1, body2):
        """
        Filter data for a specific contact pair (bidirectional).
        
        Parameters:
        -----------
        body1 : str
            Name of first body
        body2 : str
            Name of second body
            
        Returns:
        --------
        pd.DataFrame
            Filtered dataframe with contacts between the two bodies
        """
        mask = ((self.df['body1'] == body1) & (self.df['body2'] == body2)) | \
               ((self.df['body1'] == body2) & (self.df['body2'] == body1))
        return self.df[mask].copy()
    
    def _compute_force_magnitude(self, df):
        """
        Compute total force magnitude from fx, fy, fz components.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Dataframe with fx, fy, fz columns
            
        Returns:
        --------
        np.ndarray
            Array of force magnitudes
        """
        return np.sqrt(df['fx']**2 + df['fy']**2 + df['fz']**2)
    
    def _compute_friction_magnitude(self, df):
        """
        Compute total friction force magnitude.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Dataframe with friction_fx, friction_fy, friction_fz columns
            
        Returns:
        --------
        np.ndarray
            Array of friction force magnitudes
        """
        return np.sqrt(df['friction_fx']**2 + df['friction_fy']**2 + df['friction_fz']**2)
    
    def get_contact_pair_data(self, body1, body2):
        """
        Get processed contact data for a specific body pair.
        
        Parameters:
        -----------
        body1 : str
            Name of first body
        body2 : str
            Name of second body
            
        Returns:
        --------
        dict or None
            Dictionary containing time series data for plotting, or None if no data found.
            Keys: 'time', 'fx', 'fy', 'fz', 'force_mag', 'friction_fx', 'friction_fy', 
                  'friction_fz', 'friction_mag'
        """
        pair_data = self._filter_contact_pair(body1, body2)
        
        if len(pair_data) == 0:
            return None
        
        return {
            'time': pair_data['time'].values,
            'fx': pair_data['fx'].values,
            'fy': pair_data['fy'].values,
            'fz': pair_data['fz'].values,
            'force_mag': self._compute_force_magnitude(pair_data),
            'friction_fx': pair_data['friction_fx'].values,
            'friction_fy': pair_data['friction_fy'].values,
            'friction_fz': pair_data['friction_fz'].values,
            'friction_mag': self._compute_friction_magnitude(pair_data)
        }
    
    def get_all_contact_pairs_data(self):
        """
        Get processed contact data for all body pairs in the dataset.
        
        Returns:
        --------
        dict
            Dictionary with (body1, body2) tuples as keys and data dicts as values
        """
        unique_pairs = self._get_unique_pairs()
        all_data = {}
        
        for body1, body2 in unique_pairs:
            data = self.get_contact_pair_data(body1, body2)
            if data is not None:
                all_data[(body1, body2)] = data
                print(f"Loaded data for pair: {body1} - {body2} ({len(data['time'])} contacts)")
        
        return all_data
    
    def plot_contact_pair_forces(self, body1, body2, components=True, magnitude=True, 
                                  friction=False, **kwargs):
        """
        Plot contact forces between two bodies.
        
        Parameters:
        -----------
        body1 : str
            Name of first body
        body2 : str
            Name of second body
        components : bool, default=True
            Whether to plot individual force components (fx, fy, fz)
        magnitude : bool, default=True
            Whether to plot total force magnitude
        friction : bool, default=False
            Whether to plot friction forces
        **kwargs : dict
            Additional keyword arguments passed to plot_simulation_data
            
        Returns:
        --------
        list of (fig, ax) tuples
            List of created figure and axes objects
        """
        # Get processed data
        data = self.get_contact_pair_data(body1, body2)
        
        if data is None:
            print(f"No contact data found between {body1} and {body2}")
            return []
        
        print(f"Found {len(data['time'])} contact events between {body1} and {body2}")
        
        plots = []
        time_data = data['time']
        
        # Plot force components
        if components:
            force_components = {
                'Fx (Normal)': data['fx'],
                'Fy': data['fy'],
                'Fz': data['fz']
            }
            
            fig, ax = plot_simulation_data(
                data_y=force_components,
                data_x=time_data,
                title=f"Contact Force Components: {body1} - {body2}",
                y_label="Force (N)",
                x_label="Time (s)",
                **kwargs
            )
            plots.append((fig, ax))
        
        # Plot force magnitude
        if magnitude:
            fig, ax = plot_simulation_data(
                data_y=data['force_mag'],
                data_x=time_data,
                title=f"Total Contact Force Magnitude: {body1} - {body2}",
                y_label="Force Magnitude (N)",
                x_label="Time (s)",
                **kwargs
            )
            plots.append((fig, ax))
        
        # Plot friction forces
        if friction:
            friction_components = {
                'Friction Fx': data['friction_fx'],
                'Friction Fy': data['friction_fy'],
                'Friction Fz': data['friction_fz']
            }
            
            fig, ax = plot_simulation_data(
                data_y=friction_components,
                data_x=time_data,
                title=f"Friction Force Components: {body1} - {body2}",
                y_label="Friction Force (N)",
                x_label="Time (s)",
                **kwargs
            )
            plots.append((fig, ax))
            
            # Also plot friction magnitude
            fig, ax = plot_simulation_data(
                data_y=data['friction_mag'],
                data_x=time_data,
                title=f"Total Friction Force Magnitude: {body1} - {body2}",
                y_label="Friction Magnitude (N)",
                x_label="Time (s)",
                **kwargs
            )
            plots.append((fig, ax))
        
        return plots
    
    def plot_multiple_pairs(self, pair_list, magnitude_only=True, **kwargs):
        """
        Plot contact forces for multiple body pairs on the same plot.
        
        Parameters:
        -----------
        pair_list : list of tuple
            List of (body1, body2) tuples to plot
        magnitude_only : bool, default=True
            If True, only plot force magnitudes. Otherwise plot components too.
        **kwargs : dict
            Additional keyword arguments passed to plot_simulation_data
            
        Returns:
        --------
        fig, ax : matplotlib Figure and Axes
        """
        # Prepare data dictionary for multiple series
        force_data = {}
        time_data = None
        
        for body1, body2 in pair_list:
            data = self.get_contact_pair_data(body1, body2)
            
            if data is None:
                continue
            
            # Use first pair's time data as reference
            if time_data is None:
                time_data = data['time']
            
            force_data[f"{body1} - {body2}"] = data['force_mag']
        
        if not force_data:
            print("No valid contact pairs found")
            return None, None
        
        # Plot all pairs together
        fig, ax = plot_simulation_data(
            data_y=force_data,
            data_x=time_data,
            title="Contact Force Magnitudes - Multiple Pairs",
            y_label="Force Magnitude (N)",
            x_label="Time (s)",
            **kwargs
        )
        
        return fig, ax
    
    def plot_dashboard(self, pair_list=None, include_friction=False, figsize=(20, 12)):
        """
        Create a comprehensive dashboard with multiple subplots for contact pairs.
        
        Parameters:
        -----------
        pair_list : list of tuple, optional
            List of (body1, body2) tuples to plot. If None, plots all pairs with data.
        include_friction : bool, default=False
            Whether to include friction force plots
        figsize : tuple, default=(20, 12)
            Figure size (width, height)
            
        Returns:
        --------
        fig : matplotlib Figure
            The dashboard figure
        """
        # If no pair_list provided, get all pairs with data
        if pair_list is None:
            print("No pair list provided. Auto-detecting all contact pairs...")
            all_data = self.get_all_contact_pairs_data()
            pair_list = list(all_data.keys())
            print(f"Found {len(pair_list)} contact pairs with data")
        else:
            all_data = {}
            for body1, body2 in pair_list:
                data = self.get_contact_pair_data(body1, body2)
                if data is not None:
                    all_data[(body1, body2)] = data
        
        if not all_data:
            print("No contact pairs with data found")
            return None
        
        num_pairs = len(all_data)
        
        # Determine grid layout
        if include_friction:
            # For each pair: components, magnitude, friction components, friction magnitude
            rows = num_pairs * 2 + 1  # 2 rows per pair + 1 for comparison
            cols = 2
        else:
            # For each pair: components, magnitude
            rows = num_pairs + 1  # 1 row per pair + 1 for comparison
            cols = 2
        
        # Create figure with subplots
        fig = plt.figure(figsize=figsize)
        fig.suptitle(' ', fontsize=16, fontweight='bold')
        
        plot_idx = 1
        
        # Plot each pair
        for (body1, body2), data in all_data.items():
            time_data = data['time']
            
            # Plot 1: Force components
            ax1 = plt.subplot(rows, cols, plot_idx)
            plot_idx += 1
            
            ax1.plot(time_data, data['fx'], label='Fx', linewidth=1.5)
            ax1.plot(time_data, data['fy'], label='Fy', linewidth=1.5)
            ax1.plot(time_data, data['fz'], label='Fz', linewidth=1.5)
            ax1.set_title(f'Force Components: {body1} - {body2}', fontsize=10, fontweight='bold')
            ax1.set_xlabel('Time (s)', fontsize=9)
            ax1.set_ylabel('Force (N)', fontsize=9)
            ax1.legend(fontsize=8)
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: Force magnitude
            ax2 = plt.subplot(rows, cols, plot_idx)
            plot_idx += 1
            
            ax2.plot(time_data, data['force_mag'], color='darkblue', linewidth=2)
            ax2.set_title(f'Force Magnitude: {body1} - {body2}', fontsize=10, fontweight='bold')
            ax2.set_xlabel('Time (s)', fontsize=9)
            ax2.set_ylabel('Force Magnitude (N)', fontsize=9)
            ax2.grid(True, alpha=0.3)
            
            # Add statistics text
            stats_text = f'Max: {np.max(data["force_mag"]):.2f} N\nMean: {np.mean(data["force_mag"]):.2f} N'
            ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes,
                    fontsize=8, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            # Plot friction if requested
            if include_friction:
                # Plot 3: Friction components
                ax3 = plt.subplot(rows, cols, plot_idx)
                plot_idx += 1
                
                ax3.plot(time_data, data['friction_fx'], label='Friction Fx', linewidth=1.5)
                ax3.plot(time_data, data['friction_fy'], label='Friction Fy', linewidth=1.5)
                ax3.plot(time_data, data['friction_fz'], label='Friction Fz', linewidth=1.5)
                ax3.set_title(f'Friction Components: {body1} - {body2}', fontsize=10, fontweight='bold')
                ax3.set_xlabel('Time (s)', fontsize=9)
                ax3.set_ylabel('Friction Force (N)', fontsize=9)
                ax3.legend(fontsize=8)
                ax3.grid(True, alpha=0.3)
                
                # Plot 4: Friction magnitude
                ax4 = plt.subplot(rows, cols, plot_idx)
                plot_idx += 1
                
                ax4.plot(time_data, data['friction_mag'], color='darkred', linewidth=2)
                ax4.set_title(f'Friction Magnitude: {body1} - {body2}', fontsize=10, fontweight='bold')
                ax4.set_xlabel('Time (s)', fontsize=9)
                ax4.set_ylabel('Friction Magnitude (N)', fontsize=9)
                ax4.grid(True, alpha=0.3)
        
        # Final plot: Comparison of all pairs
        if all_data:
            ax_comp = plt.subplot(rows, cols, plot_idx)
            
            for (body1, body2), data in all_data.items():
                ax_comp.plot(data['time'], data['force_mag'], label=f'{body1} - {body2}', linewidth=2)
            
            ax_comp.set_title('Force Magnitude Comparison - All Pairs', fontsize=10, fontweight='bold')
            ax_comp.set_xlabel('Time (s)', fontsize=9)
            ax_comp.set_ylabel('Force Magnitude (N)', fontsize=9)
            ax_comp.legend(fontsize=8)
            ax_comp.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def get_statistics(self, body1, body2):
        """
        Get statistics about contact forces between two bodies.
        
        Parameters:
        -----------
        body1 : str
            Name of first body
        body2 : str
            Name of second body
            
        Returns:
        --------
        dict
            Dictionary with force statistics
        """
        data = self.get_contact_pair_data(body1, body2)
        
        if data is None:
            return None
        
        stats = {
            'num_contacts': len(data['time']),
            'mean_force': np.mean(data['force_mag']),
            'max_force': np.max(data['force_mag']),
            'min_force': np.min(data['force_mag']),
            'std_force': np.std(data['force_mag']),
            'duration': data['time'].max() - data['time'].min()
        }
        
        return stats

