class VisualComponent:
    """Represents a processed visual component with its export data."""
    def __init__(self, folder_name, obj_path, rel_obj_path):
        self.folder_name = folder_name
        self.obj_path = obj_path
        self.rel_obj_path = rel_obj_path
