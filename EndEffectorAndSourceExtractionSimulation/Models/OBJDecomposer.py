import sqlite3
import os
import subprocess
import pandas as pd
from pathlib import Path
import json
import concurrent.futures
import threading

class OBJDecomposer:
    def __init__(self, db_path='Decomposition/selection_sets.db', assembly_folder='Decomposition'):
        self.db_path = db_path
        self.assembly_folder = assembly_folder
        self.settings = self.get_decomposition_settings()
        self.components = self.get_components()
        self.visuals = self.get_visuals()  # New: Load visual meshes
        self.joined_settings_components = self.create_joined_table()
        self.visual_components = self.create_visual_components()  # New: Create visual processing list
        
    def get_decomposition_settings(self):
        """Load decomposition settings from database"""
        conn = sqlite3.connect(self.db_path)
        
        try:
            query = '''
            SELECT 
                component_clean_name,
                decompose,
                texture_resize_percent,
                preprocess_resolution,
                threshold,
                mcts_iterations,
                mcts_max_depth,
                mcts_nodes,
                resolution,
                pca,
                max_convex_hull,
                quality_preset
            FROM decomposition_settings
            '''
            
            settings_df = pd.read_sql_query(query, conn)
            return settings_df
            
        except Exception as e:
            print(f"Error loading decomposition settings: {e}")
            return pd.DataFrame()
        finally:
            conn.close()

    def get_components(self):
        """Get components from database"""
        conn = sqlite3.connect(self.db_path)
        query = '''
        SELECT 
            id,
            clean_name,
            obj_file,
            created_at
        FROM components
        ORDER BY clean_name
        '''
        components_df = pd.read_sql_query(query, conn)
        conn.close()
        return components_df

    def get_visuals(self):
        """Get visual meshes from database"""
        conn = sqlite3.connect(self.db_path)
        
        try:
            query = '''
            SELECT 
                id,
                class_id,
                component_name,
                clean_name,
                obj_file,
                obj_folder,
                is_class_visual,
                position_x,
                position_y,
                position_z,
                created_at
            FROM visuals
            ORDER BY clean_name
            '''
            
            visuals_df = pd.read_sql_query(query, conn)
            return visuals_df
            
        except Exception as e:
            print(f"Error loading visuals: {e}")
            return pd.DataFrame()
        finally:
            conn.close()
        
    def create_joined_table(self):
        """Create a combined table of settings and components"""
        if self.settings.empty or self.components.empty:
            print("Cannot join tables - one or both are empty")
            return pd.DataFrame()
        
        # Merge settings with components on clean_name
        joined = pd.merge(
            self.components, 
            self.settings, 
            left_on='clean_name', 
            right_on='component_clean_name', 
            how='inner'  # Only include components that have settings
        )
        
        print(f"Joined {len(joined)} components with their settings")
        return joined

    def create_visual_components(self):
        """Create visual components list for processing"""
        if self.visuals.empty:
            print("No visual components found")
            return pd.DataFrame()
        
        # Add default visual processing settings
        visual_components = self.visuals.copy()
        
        # Visual meshes: no decomposition, material separation only
        visual_components['decompose'] = False
        visual_components['texture_resize_percent'] = 1.0
        visual_components['separate_materials'] = True  # New flag for material separation
        
        print(f"Created {len(visual_components)} visual components for processing")
        return visual_components
    
    def create_obj2mjcf_command(self, component_row, is_visual=False):
        """Create obj2mjcf command based on component settings"""
        
        # Updated: Use assembly folder path with component subfolder
        component_path = os.path.join(self.assembly_folder, component_row['clean_name'])
        
        # Base command with updated path
        cmd = [
            'obj2mjcf',
            '--obj-dir', str(component_path),  # Updated to use Assemblyfiles/ComponentName
            '--save-mjcf',
            '--compile-model',
            '--overwrite'
        ]
        
        # Add texture resize if different from default
        if component_row['texture_resize_percent'] != 1.0:
            cmd.extend(['--texture-resize-percent', str(component_row['texture_resize_percent'])])
        
        # Add decomposition if enabled
        if component_row['decompose']:
            cmd.append('--decompose')
            
            # Add CoACD arguments
            cmd.extend([
                '--coacd-args.preprocess-resolution', str(int(component_row['preprocess_resolution'])),
                '--coacd-args.threshold', str(component_row['threshold']),
                '--coacd-args.mcts-iterations', str(int(component_row['mcts_iterations'])),
                '--coacd-args.mcts-max-depth', str(int(component_row['mcts_max_depth'])),
                '--coacd-args.mcts-nodes', str(int(component_row['mcts_nodes'])),
                '--coacd-args.resolution', str(int(component_row['resolution']))
            ])
            
            # Add PCA if enabled
            if component_row['pca']:
                cmd.append('--coacd-args.pca')
            
            # Add max convex hull limit if specified
            if component_row['max_convex_hull'] > 0:
                cmd.extend(['--coacd-args.max-convex-hull', str(int(component_row['max_convex_hull']))])
        
        return cmd

    def create_obj2mjcf_command_visual(self, visual_row):
        """Create obj2mjcf command specifically for visual meshes"""
        
        # For visuals: construct path from obj_folder in visuals table
        # Visual files are in Assemblyfiles/Visuals, not FusionSelectionExports
        visual_path = os.path.join(self.assembly_folder, "Visuals", visual_row['obj_folder'])
        
        # Base command for visuals - no decomposition, material separation only
        cmd = [
            'obj2mjcf',
            '--obj-dir', str(visual_path),
            '--save-mjcf',
            '--compile-model',
            '--overwrite',
            '--no-decompose'  # Explicitly disable decomposition for visuals
        ]
        
        # Add texture resize if needed
        texture_resize = visual_row.get('texture_resize_percent', 1.0)
        if texture_resize != 1.0:
            cmd.extend(['--texture-resize-percent', str(texture_resize)])
        
        return cmd

        
    def decompose_single_component(self, component):
        """Process a single component - designed for parallel execution"""
        cmd = self.create_obj2mjcf_command(component)
        
        # Thread-safe printing with component name
        with threading.Lock():
            print(f"[{component['clean_name']}] Running command: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            with threading.Lock():
                print(f"[{component['clean_name']}] ✓ Decomposition successful")
            
            return {
                'component': component['clean_name'],
                'status': 'success',
                'stdout': result.stdout,
                'stderr': result.stderr
            }
        except subprocess.CalledProcessError as e:
            with threading.Lock():
                print(f"[{component['clean_name']}] ✗ Error: {e.stderr}")
            
            return {
                'component': component['clean_name'],
                'status': 'failed',
                'error': e.stderr,
                'returncode': e.returncode
            }
        except Exception as e:
            with threading.Lock():
                print(f"[{component['clean_name']}] ✗ Exception: {str(e)}")
            
            return {
                'component': component['clean_name'],
                'status': 'exception',
                'error': str(e)
            }
    
    def decompose_single_visual(self, visual):
        """Process a single visual mesh - designed for parallel execution"""
        cmd = self.create_obj2mjcf_command_visual(visual)
        
        # Thread-safe printing with visual name
        with threading.Lock():
            print(f"[Visual] [{visual['clean_name']}] Running command: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            with threading.Lock():
                print(f"[Visual] [{visual['clean_name']}] ✓ Processing successful")
            
            return {
                'component': visual['clean_name'],
                'type': 'visual',
                'status': 'success',
                'stdout': result.stdout,
                'stderr': result.stderr
            }
        except subprocess.CalledProcessError as e:
            with threading.Lock():
                print(f"[Visual] [{visual['clean_name']}] ✗ Error: {e.stderr}")
            
            return {
                'component': visual['clean_name'],
                'type': 'visual',
                'status': 'failed',
                'error': e.stderr,
                'returncode': e.returncode
            }
        except Exception as e:
            with threading.Lock():
                print(f"[Visual] [{visual['clean_name']}] ✗ Exception: {str(e)}")
            
            return {
                'component': visual['clean_name'],
                'type': 'visual',
                'status': 'exception',
                'error': str(e)
            }
    
    def verify_visual_structure(self):
        """Verify that visual mesh files exist"""
        missing_visuals = []
        
        for _, visual in self.visual_components.iterrows():
            # Construct the full path to the visual OBJ file in Assemblyfiles/Visuals
            obj_file_path = os.path.join(self.assembly_folder, "Visuals", visual['obj_file'])
            
            if not os.path.exists(obj_file_path):
                missing_visuals.append(visual['clean_name'])
        
        if missing_visuals:
            print(f"Warning: Missing visual mesh files in {self.assembly_folder}/Visuals/:")
            for vis in missing_visuals:
                print(f"  - {vis}")
            return False
        
        print(f"✓ All {len(self.visual_components)} visual mesh files found in {self.assembly_folder}/Visuals/")
        return True
    
    def decompose_all_multiprocessing(self, max_workers=4):
        """Multi-threaded decomposition using ThreadPoolExecutor"""
    
        
        # Filter for enabled components only
        enabled_components = self.joined_settings_components[
            self.joined_settings_components['decompose'] == 1
        ]
        

        print(f"Starting parallel decomposition of {len(enabled_components)} components with {max_workers} workers...")
        
        # Convert DataFrame rows to list for parallel processing
        components_list = [component for _, component in enabled_components.iterrows()]
        
        results = []
        completed = 0
        total = len(components_list)
        
        # Use ThreadPoolExecutor for parallel execution
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_component = {
                executor.submit(self.decompose_single_component, component): component['clean_name']
                for component in components_list
            }
            
            # Process results as they complete
            for future in concurrent.futures.as_completed(future_to_component):
                component_name = future_to_component[future]
                try:
                    result = future.result()
                    results.append(result)
                    completed += 1
                    
                    print(f"Progress: {completed}/{total} completed ({component_name})")
                    
                except Exception as e:
                    print(f"Exception occurred for {component_name}: {e}")
                    results.append({
                        'component': component_name,
                        'status': 'exception',
                        'error': str(e)
                    })
                    completed += 1
        

        
        return results

    def process_visuals_only(self, max_workers=4):
        """Process only visual meshes (no decomposition, material separation only)"""
        
        if self.visual_components.empty:
            print("No visual components found to process")
            return []
        
        # Verify visual structure
        if not self.verify_visual_structure():
            print("❌ Visual structure verification failed for some files. Continuing with available files...")
        
        print(f"Starting parallel processing of {len(self.visual_components)} visual meshes with {max_workers} workers...")
        print("Visual meshes will be processed without decomposition, materials will be separated automatically")
        
        # Convert DataFrame rows to list for parallel processing
        visuals_list = [visual for _, visual in self.visual_components.iterrows()]
        
        results = []
        completed = 0
        total = len(visuals_list)
        
        # Use ThreadPoolExecutor for parallel execution
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_visual = {
                executor.submit(self.decompose_single_visual, visual): visual['clean_name']
                for visual in visuals_list
            }
            
            # Process results as they complete
            for future in concurrent.futures.as_completed(future_to_visual):
                visual_name = future_to_visual[future]
                try:
                    result = future.result()
                    results.append(result)
                    completed += 1
                    
                    print(f"Progress: {completed}/{total} completed (visual: {visual_name})")
                    
                except Exception as e:
                    print(f"Exception occurred for visual {visual_name}: {e}")
                    results.append({
                        'component': visual_name,
                        'type': 'visual',
                        'status': 'exception',
                        'error': str(e)
                    })
                    completed += 1
        
        # Print summary
        successful = len([r for r in results if r['status'] == 'success'])
        failed = len([r for r in results if r['status'] == 'failed'])
        exceptions = len([r for r in results if r['status'] == 'exception'])
        
        print(f"\n📊 Visual Processing Summary:")
        print(f"  ✓ Successful: {successful}")
        print(f"  ✗ Failed: {failed}")
        print(f"  ⚠ Exceptions: {exceptions}")
        
        return results

    def process_both(self, max_workers=4):
        """Process both components and visuals"""
        print("=== Processing Components ===")
        component_results = self.decompose_all_multiprocessing(max_workers=max_workers)
        
        print("\n=== Processing Visuals ===")
        visual_results = self.process_visuals_only(max_workers=max_workers)
        
        # Combine results
        all_results = component_results + visual_results
        
        # Print combined summary
        comp_success = len([r for r in component_results if r['status'] == 'success'])
        comp_failed = len([r for r in component_results if r['status'] == 'failed'])
        vis_success = len([r for r in visual_results if r['status'] == 'success'])
        vis_failed = len([r for r in visual_results if r['status'] == 'failed'])
        total_exceptions = len([r for r in all_results if r['status'] == 'exception'])
        
        print(f"\n📊 Combined Processing Summary:")
        print(f"  Components:")
        print(f"    ✓ Successful: {comp_success}")
        print(f"    ✗ Failed: {comp_failed}")
        print(f"  Visuals:")
        print(f"    ✓ Successful: {vis_success}")
        print(f"    ✗ Failed: {vis_failed}")
        print(f"  ⚠ Total Exceptions: {total_exceptions}")
        
        return all_results












