import adsk.core
import os

def create_class_names_table(c):
    c.execute('''CREATE TABLE IF NOT EXISTS class_names (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL,
        position_x REAL DEFAULT 0.0,  -- meters
        position_y REAL DEFAULT 0.0,  -- meters
        position_z REAL DEFAULT 0.0,  -- meters
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')

def create_components_table(c):
    c.execute('''CREATE TABLE IF NOT EXISTS components (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        clean_name TEXT UNIQUE,
        obj_file TEXT,
        obj_folder TEXT,
        class_id INTEGER,
        joint_id INTEGER,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (class_id) REFERENCES class_names (id))''')

def create_poses_table(c):
    c.execute('''CREATE TABLE IF NOT EXISTS poses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        component_clean_name TEXT,
        instance_number INTEGER,
        position_x REAL,  -- meters
        position_y REAL,  -- meters
        position_z REAL,  -- meters
        r00 REAL, r01 REAL, r02 REAL,
        r10 REAL, r11 REAL, r12 REAL,
        r20 REAL, r21 REAL, r22 REAL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')

def create_cylinder_table(c):
    c.execute('''CREATE TABLE IF NOT EXISTS cylinder_data (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        class_id INTEGER,
        clean_name TEXT,
        component_name TEXT,
        body_name TEXT,
        radius REAL,  -- meters
        height REAL,  -- meters
        axis_x REAL, axis_y REAL, axis_z REAL,
        origin_x REAL, origin_y REAL, origin_z REAL,  -- meters
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (class_id) REFERENCES class_names (id))''')

def create_visuals_table(c):
    """Create table to store visual component references."""
    c.execute('''CREATE TABLE IF NOT EXISTS visuals (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        class_id INTEGER,
        component_name TEXT,
        clean_name TEXT,
        obj_file TEXT,
        obj_folder TEXT,
        is_class_visual BOOLEAN DEFAULT 0,
        position_x REAL,  -- meters
        position_y REAL,  -- meters
        position_z REAL,  -- meters
        r00 REAL, r01 REAL, r02 REAL,
        r10 REAL, r11 REAL, r12 REAL,
        r20 REAL, r21 REAL, r22 REAL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (class_id) REFERENCES class_names (id))''')

def create_mass_properties_table(c):
    """Create table to store mass properties for visual meshes."""
    # Drop the old table and recreate with correct schema
    c.execute('DROP TABLE IF EXISTS mass_properties')
    
    c.execute('''CREATE TABLE mass_properties (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        obj_folder TEXT UNIQUE NOT NULL,
        density REAL DEFAULT 1000.0,
        mass REAL DEFAULT 0.0,
        com_x REAL DEFAULT 0.0,
        com_y REAL DEFAULT 0.0,
        com_z REAL DEFAULT 0.0,
        com_world_x REAL DEFAULT 0.0,
        com_world_y REAL DEFAULT 0.0,
        com_world_z REAL DEFAULT 0.0,
        ixx REAL DEFAULT 0.0,
        iyy REAL DEFAULT 0.0,
        izz REAL DEFAULT 0.0,
        ixy REAL DEFAULT 0.0,
        ixz REAL DEFAULT 0.0,
        iyz REAL DEFAULT 0.0,
        principal_ixx REAL DEFAULT 0.0,
        principal_iyy REAL DEFAULT 0.0,
        principal_izz REAL DEFAULT 0.0,
        principal_quat_w REAL DEFAULT 1.0,
        principal_quat_x REAL DEFAULT 0.0,
        principal_quat_y REAL DEFAULT 0.0,
        principal_quat_z REAL DEFAULT 0.0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')

def create_decomposition_settings_table(c):
    c.execute('''CREATE TABLE IF NOT EXISTS decomposition_settings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        component_clean_name TEXT NOT NULL,
        decompose BOOLEAN DEFAULT 0,
        texture_resize_percent REAL DEFAULT 1.0,
        preprocess_resolution INTEGER DEFAULT 50,
        threshold REAL DEFAULT 0.05,
        mcts_iterations INTEGER DEFAULT 100,
        mcts_max_depth INTEGER DEFAULT 3,
        mcts_nodes INTEGER DEFAULT 20,
        resolution INTEGER DEFAULT 2000,
        pca BOOLEAN DEFAULT 0,
        max_convex_hull INTEGER DEFAULT -1,
        quality_preset TEXT DEFAULT 'default',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (component_clean_name) REFERENCES components (clean_name)
    )''')

def create_sites_table(c):
    """Create sites table for construction points"""
    c.execute('''CREATE TABLE IF NOT EXISTS sites (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        class_name TEXT NOT NULL,
        name TEXT NOT NULL,
        full_name TEXT NOT NULL,
        site_type TEXT NOT NULL,
        position_x REAL,  -- meters
        position_y REAL,  -- meters
        position_z REAL,  -- meters
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')