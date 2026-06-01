from Services.DatabaseCreation import (
     create_class_names_table, create_components_table, create_poses_table, create_cylinder_table,
     create_visuals_table, create_mass_properties_table, create_decomposition_settings_table, create_sites_table)

def initialize_database(cur):
    create_class_names_table(cur)
    create_components_table(cur)
    create_poses_table(cur)
    create_cylinder_table(cur)
    create_visuals_table(cur)
    create_mass_properties_table(cur)
    create_decomposition_settings_table(cur)
    create_sites_table(cur)