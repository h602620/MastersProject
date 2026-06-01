from OBJDecomposer import OBJDecomposer


decomposer = OBJDecomposer(db_path='Decomposition/selection_sets.db', assembly_folder='Decomposition')

objects = decomposer.joined_settings_components.head(200) 
decomposer.process_visuals_only(max_workers=5)  
#decomposer.decompose_all_multiprocessing(max_workers=5)  
